"""Answer questions about the Li i8 manual and report the cited PDF pages."""

import argparse
import json
from pathlib import Path

from openai import APIError

from build_index import has_vector_index, vector_index_location
from src import constant
from src.client.llm_local_client import request_chat
from src.reranker.bge_m3_reranker import BGEM3ReRanker
from src.retriever.bm25_retriever import BM25
from src.retriever.faiss_retriever import FaissRetriever
from src.retriever.tfidf_retriever import TFIDF
from src.utils import merge_docs, post_processing


class ManualQA:
    def __init__(self):
        vector_path, _ = vector_index_location()
        text_index_paths = (constant.bm25_pickle_path, constant.tfidf_pickle_path)
        if not has_vector_index(vector_path) or not all(
            Path(path).is_file() for path in text_index_paths
        ):
            raise FileNotFoundError("缺少与当前手册和嵌入模型对应的索引，请运行 python build_index.py")
        self.bm25 = BM25(None, retrieve=True)
        self.tfidf = TFIDF(None, retrieve=True)
        self.vector = FaissRetriever(
            None,
            retrieve=True,
            index_path=vector_path,
            model_name=constant.embedding_model,
            device=constant.model_device,
        )
        self.reranker = BGEM3ReRanker(
            constant.reranker_model,
            max_length=384,
            device=constant.model_device,
        )

    def ask(self, question):
        question = question.strip()
        if not question:
            raise ValueError("请输入问题")
        keyword_docs = merge_docs(
            self.bm25.retrieve_topk(question, topk=8),
            self.tfidf.retrieve_topk(question, topk=8),
        )
        vector_docs = [doc for doc, _ in self.vector.retrieve_topk(question, topk=8)]
        candidates = merge_docs(keyword_docs, vector_docs)
        ranked = self.reranker.rank(question, candidates, topk=4)
        context = "\n\n".join(
            f"【{index}】（PDF 第 {doc.metadata['page']} 页）\n{doc.page_content}"
            for index, doc in enumerate(ranked, 1)
        )
        answer = post_processing(request_chat(question, context), ranked)
        if not answer["answer"] or not answer["cite_pages"]:
            return {"answer": "无答案", "cite_pages": [], "related_images": []}
        return answer


def main():
    parser = argparse.ArgumentParser(description="理想 i8 手册问答")
    parser.add_argument("question", nargs="?", help="留空可进入交互模式")
    args = parser.parse_args()
    try:
        qa = ManualQA()
        if args.question is not None:
            print(json.dumps(qa.ask(args.question), ensure_ascii=False, indent=2))
            return
        while question := input("理想 i8 问题（回车退出）：").strip():
            print(json.dumps(qa.ask(question), ensure_ascii=False, indent=2))
    except (EOFError, KeyboardInterrupt):
        return
    except APIError as error:
        parser.exit(1, f"模型服务请求失败，请检查 I8_CHAT_BASE_URL 和 I8_CHAT_MODEL（{type(error).__name__}）\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
