"""Build the Li i8 manual and a matching local FAISS index."""

import errno
import hashlib
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from build_i8_knowledge import main as build_knowledge
from src import constant
from src.retriever.faiss_retriever import FaissRetriever


def vector_index_location():
    corpus_path = Path(constant.split_docs_path)
    if not corpus_path.is_file():
        raise FileNotFoundError("找不到理想 i8 文本分块，请先运行 python build_index.py")
    corpus = corpus_path.read_bytes()
    fingerprint = hashlib.sha256(corpus + b"\0" + constant.embedding_model.encode()).hexdigest()
    return Path(constant.faiss_db_path) / fingerprint, corpus


def has_vector_index(path):
    return all((path / name).is_file() for name in ("index.faiss", "index.pkl"))


def main():
    build_knowledge()
    destination, corpus = vector_index_location()
    if not has_vector_index(destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".build-", dir=destination.parent) as temp:
            staging = Path(temp) / "index"
            FaissRetriever(
                pickle.loads(corpus),
                index_path=staging,
                model_name=constant.embedding_model,
                device=constant.model_device,
            )
            try:
                staging.rename(destination)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not has_vector_index(destination):
                    raise
    print(f"FAISS 向量索引已就绪：{destination}")


if __name__ == "__main__":
    main()
