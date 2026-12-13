# -*- coding: utf-8 -*-


import time
import pickle
import pandas as pd
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    AnnSearchRequest,
    RRFRanker,
    WeightedRanker
)
from langchain_core.documents import Document
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from pymilvus.model.reranker import BGERerankFunction

from src.fields.manual_images import ManualImages
from src.constant import bge_m3_model_path, milvus_db_path, split_docs_path
from src.client.mongodb_config import MongoConfig


EMB_BATCH = 50
MAX_TEXT_LENGTH = 4096
ID_MAX_LENGTH = 100
COL_NAME = "lixiang_i8_hybrid_bge_m3" 

mongo_collection = MongoConfig.get_collection("manual_text")
connections.connect(uri=milvus_db_path)
embedding_handler = BGEM3EmbeddingFunction(model_name=bge_m3_model_path, device="cuda")

#混合检索（稠密向量 + 稀疏向量，再融合排序）
class MilvusRetriever:
    def __init__ (self, docs, retrieve=False):
        fields = [
            # 构建查询ID，primary key
            FieldSchema(name="unique_id", dtype=DataType.VARCHAR, is_primary=True, max_length=ID_MAX_LENGTH),
            # 存储原文，dense vector和sparse vector
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=MAX_TEXT_LENGTH),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=embedding_handler.dim["dense"]),
        ]
        #它的作用是把多个 FieldSchema 打包成一张 Milvus collection 的“表结构说明书”：
        schema = CollectionSchema(fields)

        if not retrieve and utility.has_collection(COL_NAME):
            #找到COL_NAME然后调用 .drop() 将它从 Milvus 中删除。
            # 删除旧的这个 collection 及其中的数据、向量和索引
            Collection(COL_NAME).drop()

            #创建或获取collection并保存到self.col（根据 schema 创建一个同名的新 collection）
            #consistency_level="Strong"-->查询一致性设置，意思是“强一致性”。
            # 使用 Strong 会尽量保证这次搜索能看到刚插入的数据，而不会读到旧状态。
        self.col = Collection(COL_NAME, schema, consistency_level="Strong")

        sparse_index = {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"}
        dense_index = {"index_type": "AUTOINDEX", "metric_type": "IP"}
        self.col.create_index("sparse_vector", sparse_index)
        self.col.create_index("dense_vector", dense_index)
        self.col.load()

        # 如果是非检索阶段，先构建索引
        #如果当前不是“只检索模式”，就把传入的文档生成向量并写入 Milvus。
        if not retrieve:
            self.save_vectorstore(docs)

    #docs--> 提取原文和 unique_id --> BGE-M3 生成 sparse / dense 向量 
    # --> 按批次插入 Milvus collection
    def save_vectorstore(self, docs: list[str]): 

        raw_texts = [doc.page_content for doc in docs]
        unique_ids = [doc.metadata["unique_id"] for doc in docs]

        # 计算embedding
        texts_embeddings = embedding_handler(raw_texts)

        # batch embedding 插入
        for i in range(0, len(docs), EMB_BATCH):
            #batched_entities的定义顺序必须和field定义的一致
            batched_entities = [
                unique_ids[i : i + EMB_BATCH],
                raw_texts[i : i + EMB_BATCH],

                #第一个 []：从字典 texts_embeddings 中取出键为 "sparse" 的值。-->得到所有文档的稀疏向量列表
                #第二个 []：对这个向量列表做切片，只取当前批次的向量。如i=50批，[50:100]-->取到第50到第99篇文档的数据
                texts_embeddings["sparse"][i : i + EMB_BATCH],
                texts_embeddings["dense"][i : i + EMB_BATCH],
            ]
            self.col.insert(batched_entities)
        print("索引构建完成，插入了{}条数据:".format(self.col.num_entities))


    #只用dense vector做相似度检索
    #self:当前 MilvusRetriever 对象，query_dense_embedding：用户问题转换得到的稠密向量。
    #limit：希望返回多少条最相似的结果，例如 10
    def dense_search(self, query_dense_embedding, limit):
        search_params = {"metric_type": "IP", "params": {}}
        res = self.col.search(
            [query_dense_embedding],
            anns_field="dense_vector",
            limit=limit,
            output_fields=["unique_id", "text"],
            param=search_params,
        )
        return res


    def sparse_search(self, query_sparse_embedding, limit):
        search_params = {
            "metric_type": "IP",
            "params": {},
        }
        res = self.col.search(
            [query_sparse_embedding],
            anns_field="sparse_vector",
            limit=limit,
            output_fields=["unique_id", "text"],
            param=search_params,
        )
        return res


    def hybrid_search(
        self,
        query_dense_embedding,
        query_sparse_embedding,
        sparse_weight=1.0,
        dense_weight=1.0,
        limit=10,
    ):
        dense_search_params = {"metric_type": "IP", "params": {}}
        dense_req = AnnSearchRequest(
            [query_dense_embedding], "dense_vector", dense_search_params, limit=limit
        )
        sparse_search_params = {"metric_type": "IP", "params": {}}
        sparse_req = AnnSearchRequest(
            [query_sparse_embedding], "sparse_vector", sparse_search_params, limit=limit
        )
        # rerank = WeightedRanker(sparse_weight, dense_weight)
        #Milvus先进行两路召回（dense_vector语义相近的候选文档，sparse_vector → 关键词匹配的候选文档）
        #RRF再把这两路结果合并排序
        #RRF 是 Reciprocal Rank Fusion，重点看一篇文档在两路结果中的排名位置。
        # 如果一篇文档同时在 dense 和 sparse 检索中排得靠前，它融合后通常也会排得更靠前。
        rerank = RRFRanker()
        res = self.col.hybrid_search(
            [sparse_req, dense_req],
            rerank=rerank,
            limit=limit,
            output_fields=["unique_id", "text"]
        )
        return res


    def retrieve_topk(self, query, topk=10):
        t1 = time.time()
        # 抽取query的embedding 
        query_embeddings = embedding_handler.encode_queries([query])

        # 检索Topk
        hybrid_results = self.hybrid_search(
            query_embeddings["dense"][0],
            query_embeddings["sparse"][[0]],
            sparse_weight=0.7,
            dense_weight=1.0,
            limit=topk
        )[0]

        # 关联mongo数据
        related_docs = []
        for result in hybrid_results:
            search_res = mongo_collection.find_one({"unique_id": result["id"]})
            #images_list = []
            #for image in search_res["metadata"]["images_info"]:
            #    images_list.append(ManualImages(**image))
            #search_res["metadata"]["images_info"] =  images_list 
            doc = Document(page_content=search_res["page_content"], metadata=search_res["metadata"])
            related_docs.append(doc)

        return related_docs 


if __name__ == "__main__":
    from src.parser.pdf_parse import save_2_mongo

    with open(split_docs_path, "rb") as stream:
        docs = pickle.load(stream)
    save_2_mongo(docs)
    retriever = MilvusRetriever(docs)
    query = "理想 i8 支持哪些钥匙类型？"
    results = retriever.retrieve_topk(query, 2)
    for res in results:
        print(res)
        print("="*100)


