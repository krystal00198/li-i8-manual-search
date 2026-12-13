# -*- coding: utf-8 -*-

import os
import pickle
import jieba
import hashlib
from langchain.schema import Document
from langchain_community.retrievers import TFIDFRetriever

from src.constant import tfidf_pickle_path

#object是所有python类的基础父类
#__init__ 是构造方法：每次创建对象时，Python 自动调用它。
# self=新建的TFIDF对象， docs=split_docs, retrieve=False 使用默认值。
class TFIDF(object):
    def __init__(self, docs, retrieve=False, *, index_path=tfidf_pickle_path):

        # 创建待编码文档集
        self.documents = docs
        self.index_path = index_path

        # 初始化TFIDF的知识库
        #(retrieve=retrieve)->左边的retriever是get_TFIDF_retriever函数的参数retriever，右边的retriever是_init_函数的局部参数retrieve=False（也就是这里默认传入的是false）
        self.retriever = self.get_TFIDF_retriever(retrieve=retrieve)


    def get_TFIDF_retriever(self, retrieve):
        """
        获取TFIDF检索器，如果已经存在则加载，否则创建并持久化
        """
        if retrieve and os.path.exists(self.index_path):
            with open(self.index_path, 'rb') as stream:
                return pickle.load(stream)

            # retrieve=False：不读取缓存，强制重新创建索引
        else:
            #.from_documents(...) 是TFIDRetriever(LangChain提供的检索器类）提供的类方法，作用是
            # 用一批 Document 创建一个 TF-IDF 检索器
            #.from_documents括号里是两个参数，第一个是要建立索引的文档数据；第二个是给TFIDFRetriever的处理每篇文本的方法。
            tfidf_retriever = TFIDFRetriever.from_documents(
                self.documents,
                tfidf_params={"tokenizer": self.tokenize, "token_pattern": None},
            )
            #是在把创建好的 TF-IDF 检索器对象保存到二进制文件中
            with open(self.index_path, 'wb') as stream:
                pickle.dump(tfidf_retriever, stream)
        return tfidf_retriever


    @staticmethod
    def tokenize(text):
        """
        使用jieba进行中文分词
        """
        return [token for token in jieba.lcut(text) if token.strip()]


    def retrieve_topk(self, query, topk=10):
        # 获得得分在topk的文档和分数
        #.k是属性，表示每次返回多少条结果
        self.retriever.k = topk
        if self.retriever.vectorizer.tokenizer is None:
            query = " ".join(jieba.cut_for_search(query))
        ans_docs = self.retriever.invoke(query)
        return ans_docs


if __name__ == "__main__":
    texts = ["打开车窗", "空调加热", "加热座椅"]
    docs = []
    for text in texts:
        unique_id = hashlib.md5(text.encode('utf-8')).hexdigest()
        metadata = {"unique_id": unique_id}
        docs.append(Document(page_content=text, metadata=metadata))
    tfidf = TFIDF(docs)
    tfidf_res = tfidf.retrieve_topk("座椅加热", 3)
    print(tfidf_res)
