"""Local FAISS retrieval with a configurable sentence embedding model."""

from pathlib import Path

import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.constant import bce_model_path, faiss_db_path
from src.retriever.retriever import BaseRetriever


class FaissRetriever(BaseRetriever):
    def __init__(
        self, docs, retrieve=False, *, index_path=faiss_db_path,
        model_name=bce_model_path, device=None,
    ):
        index_path = Path(index_path)
        if retrieve and not index_path.is_dir() and docs is None:
            raise FileNotFoundError(f"找不到 FAISS 索引：{index_path}")
        if not retrieve and not docs:
            raise ValueError("需要提供用于构建 FAISS 索引的文档")

        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device or ("cuda" if torch.cuda.is_available() else "cpu")},
        )
        if retrieve and index_path.is_dir():
            self.vector_store = FAISS.load_local(
                str(index_path), embeddings, allow_dangerous_deserialization=True,
            )
        else:
            self.vector_store = FAISS.from_documents(docs, embeddings)
            self.vector_store.save_local(str(index_path))

    def retrieve_topk(self, query, topk):
        return self.vector_store.similarity_search_with_score(query, k=topk)

    def GetvectorStore(self):
        return self.vector_store
