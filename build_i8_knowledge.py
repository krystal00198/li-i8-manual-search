"""Rebuild the i8 text knowledge base from the locally supplied PDF manual."""

import hashlib
import json
import pickle
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import constant
from src.retriever.bm25_retriever import BM25
from src.retriever.tfidf_retriever import TFIDF

CONTENTS_PAGES = 3
PROJECT_DIR = constant.PROJECT_DIR


def path_reference(path):
    if path.is_relative_to(PROJECT_DIR):
        return path.relative_to(PROJECT_DIR).as_posix()
    return path.as_posix()


def extract_pages(pdf_path, staging_dir):
    """Read the offline manual, keeping the PDF page number and its illustrations."""
    with fitz.open(pdf_path) as manual:
        if not manual.is_pdf or len(manual) <= CONTENTS_PAGES:
            raise ValueError("理想 i8 手册 PDF 缺少正文页")

        cover = manual[0].get_text()
        match = re.search(r"网页版本号\s*(\d+)", cover)
        if not re.search(r"理想\s*i8\s*用户手册", cover, re.IGNORECASE) or not match:
            raise ValueError("请提供带有网页版本号的理想 i8 官网离线版用户手册")

        version = match.group(1)
        source = path_reference(pdf_path)
        image_dir = Path(constant.image_save_dir) / version
        chapter_titles = {}
        for page in manual[:CONTENTS_PAGES]:
            for link in page.get_links():
                target = link.get("page", -1)
                if target >= CONTENTS_PAGES:
                    title = " ".join(page.get_textbox(link["from"]).split())
                    if title:
                        chapter_titles.setdefault(target, []).append(title)

        title = "理想 i8 用户手册"
        saved_images = {}
        pages = []
        for page in manual[CONTENTS_PAGES:]:
            headings = chapter_titles.get(page.number)
            if headings:
                title = " / ".join(dict.fromkeys(headings))
            page_number = page.number + 1
            images = []
            seen = set()
            for xref, _, width, height, *_ in page.get_images(full=True):
                if xref in seen or min(width, height) <= 34:
                    continue
                seen.add(xref)
                if xref not in saved_images:
                    image = manual.extract_image(xref)
                    name = f"image-{xref}.{image['ext']}"
                    (staging_dir / name).write_bytes(image["image"])
                    saved_images[xref] = path_reference(image_dir / name)
                images.append({
                    "image_path": saved_images[xref],
                    "page": page_number,
                    "title": title,
                })
            pages.append({
                "source": source,
                "manual_version": version,
                "page": page_number,
                "title": title,
                "images_info": images,
                "text": page.get_text(sort=True).strip(),
            })
    return pages, image_dir


def make_documents(pages):
    raw_docs = [
        Document(
            page_content=page["text"],
            metadata={k: v for k, v in page.items() if k != "text"},
        )
        for page in pages
        if page["text"]
    ]
    if not raw_docs:
        raise ValueError("该 PDF 中没有可索引的文字")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "，", ""],
    )
    split_docs = []
    for doc in raw_docs:
        key = f"{doc.metadata['manual_version']}:{doc.metadata['page']}"
        doc.metadata["unique_id"] = hashlib.md5(key.encode()).hexdigest()
        for index, chunk in enumerate(splitter.split_documents([doc])):
            chunk.metadata["unique_id"] = hashlib.md5(f"{key}:{index}".encode()).hexdigest()
            split_docs.append(chunk)
    return raw_docs, split_docs


def main():
    pdf_path = Path(constant.pdf_path)
    if not pdf_path.is_file():
        raise SystemExit(f"理想 i8 手册 PDF 不存在：{pdf_path}")

    data_dir = pdf_path.parent
    with TemporaryDirectory(prefix=".i8-build-", dir=data_dir) as temp:
        staging = Path(temp)
        images_staging = staging / "images"
        images_staging.mkdir()
        pages, image_dir = extract_pages(pdf_path, images_staging)
        raw_docs, split_docs = make_documents(pages)

        outputs = {
            "manual.json": Path(constant.raw_docs_path).with_name("manual.json"),
            "raw_docs.pkl": Path(constant.raw_docs_path),
            "clean_docs.pkl": Path(constant.clean_docs_path),
            "split_docs.pkl": Path(constant.split_docs_path),
            "tfidfretriever.pkl": Path(constant.tfidf_pickle_path),
            "bm25retriever.pkl": Path(constant.bm25_pickle_path),
        }
        (staging / "manual.json").write_text(
            json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # The PDF already contains selectable text, so the clean cache preserves
        # the extracted instructions without an LLM rewriting them.
        for name, docs in (
            ("raw_docs.pkl", raw_docs),
            ("clean_docs.pkl", raw_docs),
            ("split_docs.pkl", split_docs),
        ):
            with (staging / name).open("wb") as stream:
                pickle.dump(docs, stream)
        TFIDF(split_docs, index_path=staging / "tfidfretriever.pkl")
        BM25(split_docs, index_path=staging / "bm25retriever.pkl")

        image_dir.mkdir(parents=True, exist_ok=True)
        for image in images_staging.iterdir():
            shutil.move(image, image_dir / image.name)
        for name, path in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(path)

    print(
        f"理想 i8 手册版本 {pages[0]['manual_version']}："
        f"{len(pages)} 页正文，{len(split_docs)} 个文本片段，"
        f"{len(set(img['image_path'] for page in pages for img in page['images_info']))} 张插图"
    )


if __name__ == "__main__":
    main()
