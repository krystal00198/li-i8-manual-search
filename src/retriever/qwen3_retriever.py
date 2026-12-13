# -*- coding: utf-8 -*-


import os
import jieba
import torch
import hashlib
import torch
from typing import List
import torch.nn.functional as F
from torch import Tensor
from modelscope import AutoTokenizer, AutoModel
from langchain.schema import Document
from langchain.embeddings.base import Embeddings
from langchain_community.vectorstores import FAISS
from src.constant import faiss_qwen_db_path, qwen3_embedding_model_path 
from src.retriever.retriever import BaseRetriever


# ======================
# 自定义 Embedding 类
# ======================
'''
class Qwen3Embeddings(Embeddings):
    """自定义 Transformers 嵌入模型"""

    def __init__(self, model_name: str, device: str = "cuda:0"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self.eod_id = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        #self.max_length = 8192
        self.max_length = 4096
        self.batch_size = 2
        self.task = 'Given a web search query, retrieve relevant passages that answer the query'


    def last_token_pool(self, last_hidden_states: Tensor,
                     attention_mask: Tensor) -> Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


    def get_detailed_instruct(self, task_description: str, query: str) -> str:
        return f'Instruct: {task_description}\nQuery:{query}'

    def tokenize(self, tokenizer, input_texts, eod_id, max_length):
        batch_dict = tokenizer(input_texts, padding=False, truncation=True, max_length=max_length-2)
        for seq, att in zip(batch_dict["input_ids"], batch_dict["attention_mask"]):
            seq.append(self.eod_id)
            att.append(1)
        batch_dict = tokenizer.pad(batch_dict, padding=True, return_tensors="pt")
        return batch_dict

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """文档嵌入"""
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        """查询嵌入"""
        queries = [
            self.get_detailed_instruct(self.task, text)
        ]
        return self._embed(queries)[0]

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """实际嵌入实现"""
        # Tokenize the input texts
        batch_dict = self.tokenize(self.tokenizer, texts, self.eod_id, self.max_length)
        batch_dict.to(self.model.device)
        with torch.no_grad():
            outputs =self.model(**batch_dict)
            embeddings = self.last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])

        # normalize embeddings
        embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().detach().numpy().tolist()
'''
class Qwen3Embeddings(Embeddings):
    """自定义 Transformers 嵌入模型（防 OOM 修复版）"""

    def __init__(self, model_name: str, device: str = "cuda:0"):
        self.device = device
        # === 修复1: 正确加载 tokenizer 和 model（启用 float16 + 自动设备映射）===
        #AutoTokenizer.from_pretrained用来加载模型:从指定模型路径加载 tokenizer，并保存到self.tokenier
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            padding_side='left',
            trust_remote_code=True
        )
        #从模型路径加载真正的神经网络权重，并保存到self.model
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,      # 关键：显存减半
            device_map="auto"               # 关键：自动分配 GPU/CPU
        )
        #将模型切换为推理模式（evaluation mode)
        self.model.eval()

        
        # === 修复2: 正确获取 EOS token ID ===
        # 这几行是在配置 tokenizer 的“结束 token”、最大文本长度，以及查询向量的任务指令。
        #eos 是 End Of Sequence，序列结束 token。
        self.eod_id = self.tokenizer.eos_token_id if hasattr(self.tokenizer, 'eos_token_id') else self.tokenizer.pad_token_id
        
        # === 修复3: 限制 max_length（关键！）===
        self.max_length = 512  # 从 8192 降到 512
        # 指令
        self.task = 'Given a web search query, retrieve relevant passages that answer the query'

    def last_token_pool(self, last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

    def get_detailed_instruct(self, task_description: str, query: str) -> str:
        return f'Instruct: {task_description}\nQuery:{query}'

    def tokenize(self, tokenizer, input_texts, eod_id, max_length):
    # 获取 EOS token 的字符串表示（Qwen 通常是 ""）
        try:
            eos_str = tokenizer.decode([eod_id], skip_special_tokens=False)
        except:
            eos_str = tokenizer.eos_token or ""
        
        # 拼接 EOS 到每条文本末尾
        texts_with_eos = [text + eos_str for text in input_texts]
        
        # 一次性 tokenize + truncate + pad
        return tokenizer(
            texts_with_eos,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """文档嵌入 —— 分批处理防 OOM"""
        all_embeddings = []
        batch_size = 1  # 关键：小 batch
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self._embed(batch)
            all_embeddings.extend(embeddings)
            torch.cuda.empty_cache()  # 清理显存
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        queries = [self.get_detailed_instruct(self.task, text)]
        return self._embed(queries)[0]

    def _embed(self, texts: List[str]) -> List[List[float]]:
        batch_dict = self.tokenize(self.tokenizer, texts, self.eod_id, self.max_length)
        batch_dict = {k: v.to(self.model.device) for k, v in batch_dict.items()}  # 安全迁移设备
        
        with torch.no_grad():
            outputs = self.model(**batch_dict)
            embeddings = self.last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
            embeddings = F.normalize(embeddings, p=2, dim=1)
        
        return embeddings.cpu().float().numpy().tolist()  # 转 float 防精度问题

class FaissRetriever(BaseRetriever):
    def __init__(self, docs, retrieve=False):
        self.embeddings = Qwen3Embeddings(
            model_name=qwen3_embedding_model_path
        )

        if retrieve and os.path.exists(faiss_qwen_db_path):
            # 如果之前已经有向量化的结果，直接用
            #从磁盘加载已经创建好的 FAISS 向量库。加载结果保存到self.vector_store
            self.vector_store = FAISS.load_local(faiss_qwen_db_path, self.embeddings, allow_dangerous_deserialization=True)
        else:
            #重新建索引--》结果是一个包含文本内容，metadata,对应向量索引的FAISS向量库
            self.vector_store = FAISS.from_documents(docs, self.embeddings)
            # 对向量结果做一个持久化--》将刚创建的 FAISS 索引写到本地文件路径。
            self.vector_store.save_local(faiss_qwen_db_path)

        # 使用完模型后释放显存
        #删除当前 FaissRetriever 对象上的：self.embeddings这个属性引用
        #FAISS 索引创建完成后，尝试释放 Qwen3 Embedding 模型占用的 GPU 显存。
        del self.embeddings
        #是 PyTorch 提供的方法，用来清理 GPU 显存缓存。
        torch.cuda.empty_cache()

    def retrieve_topk(self, query, topk):
        # 获取top-K分数最高的文档块，并仅返回 Document 对象
        results = self.vector_store.similarity_search_with_score(query, k=topk)
        documents = [doc for doc, score in results]  #  提取 Document
        return documents  # 返回 List[Document]，若想返回文档块加分数只需把documents = [doc for doc, score in results] 注释掉

    # 返回faiss向量检索对象
    def GetvectorStore(self):
        return self.vector_store


if __name__ == "__main__":
    texts = ["打开车窗", "空调加热", "加热座椅"]
    docs = []
    for text in texts:
        unique_id = hashlib.md5(text.encode('utf-8')).hexdigest()
        metadata = {"unique_id": unique_id}
        docs.append(Document(page_content=text, metadata=metadata))

    # faiss 召回: bce-base, 类似的embedding模型还可以采用gte, m3e, bge
    bce_faissretriever = FaissRetriever(docs)
    bce_faiss_ans = bce_faissretriever.retrieve_topk("座椅加热", 3)
    print(bce_faiss_ans)
