"""Paths and runtime configuration for the Li i8 manual project."""

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
base_dir = str(PROJECT_DIR) + "/"
data_dir = Path(os.environ.get("I8_DATA_DIR") or PROJECT_DIR / "data").expanduser().resolve()
model_dir = PROJECT_DIR / "models"

pdf_path = str(data_dir / "Lixiang_i8_Manual.pdf")
stopwords_path = str(PROJECT_DIR / "data" / "stopwords.txt")
image_save_dir = str(data_dir / "saved_images_lixiang_i8")

processed_dir = data_dir / "processed_docs_lixiang_i8"
raw_docs_path = str(processed_dir / "raw_docs.pkl")
clean_docs_path = str(processed_dir / "clean_docs.pkl")
split_docs_path = str(processed_dir / "split_docs.pkl")

index_dir = data_dir / "saved_index_lixiang_i8"
bm25_pickle_path = str(index_dir / "bm25retriever.pkl")
tfidf_pickle_path = str(index_dir / "tfidfretriever.pkl")
faiss_db_path = str(index_dir / "faiss.db")
faiss_qwen_db_path = str(index_dir / "faiss_qwen.db")
milvus_db_path = os.environ.get("I8_MILVUS_URI") or str(index_dir / "milvus.db")

qa_dir = data_dir / "qa_pairs_lixiang_i8"
rerank_data_dir = data_dir / "rerank_data_lixiang_i8"
summary_data_dir = data_dir / "summary_data_lixiang_i8"

embedding_model = os.environ.get("I8_EMBEDDING_MODEL") or "BAAI/bge-small-zh-v1.5"
reranker_model = (
    os.environ.get("I8_RERANKER_MODEL") or "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
model_device = os.environ.get("I8_MODEL_DEVICE") or "cpu"
chat_base_url = os.environ.get("I8_CHAT_BASE_URL") or "http://127.0.0.1:11434/v1"
chat_model = os.environ.get("I8_CHAT_MODEL") or "qwen2.5:1.5b"

# Models used by the optional experimental scripts.
m3e_small_model_path = str(model_dir / "AI-ModelScope" / "m3e-small")
bge_m3_model_path = str(model_dir / "BAAI" / "bge-m3")
bce_model_path = str(model_dir / "maidalun" / "bce-embedding-base_v1")
qwen3_embedding_model_path = str(model_dir / "Qwen" / "Qwen3-Embedding-0.6B")
qwen3_reranker_model_path = str(model_dir / "Qwen" / "Qwen3-Reranker-0.6B")
qwen3_4b_reranker_model_path = str(model_dir / "Qwen" / "Qwen3-Reranker-4B")
bge_reranker_model_path = str(model_dir / "BAAI" / "bge-reranker-v2-m3")
text2vec_model_path = str(model_dir / "Jerry0" / "text2vec-base-chinese")
bge_reranker_tuned_model_path = (
    os.environ.get("I8_BGE_RERANKER_CHECKPOINT") or bge_reranker_model_path
)
qwen3_4b_reranker_tuned_model_path = (
    os.environ.get("I8_QWEN_RERANKER_CHECKPOINT") or qwen3_4b_reranker_model_path
)
