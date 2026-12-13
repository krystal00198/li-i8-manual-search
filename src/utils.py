import re

from langchain_core.documents import Document


def merge_docs(docs1, docs2):
    merged = {}
    manual_collection = None
    for doc in (*docs1, *docs2):
        parent_id = doc.metadata.get("parent_id")
        if parent_id:
            if manual_collection is None:
                from src.client.mongodb_config import MongoConfig

                manual_collection = MongoConfig.get_collection("manual_text")
            record = manual_collection.find_one({"unique_id": parent_id})
            if record:
                doc = Document(page_content=record["page_content"], metadata=record["metadata"])
        key = doc.metadata.get("unique_id") or (
            doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content,
        )
        merged.setdefault(key, doc)
    return list(merged.values())


def post_processing(response, docs):
    citation = r"【\s*(\d+(?:\s*[,，、]\s*\d+)*)\s*】"
    indices = dict.fromkeys(
        int(number)
        for group in re.findall(citation, response)
        for number in re.findall(r"\d+", group)
    )
    answer = re.sub(citation, "", response).strip()
    extracted = re.sub(r"\s+", "", answer).rstrip("。")
    if not indices and len(extracted) >= 8:
        # Recover a missing citation only for text that appears verbatim in a passage.
        indices = dict.fromkeys(
            index for index, doc in enumerate(docs, 1)
            if extracted in re.sub(r"\s+", "", doc.page_content)
        )
    images = {}
    pages = set()
    for index in indices:
        if not 1 <= index <= len(docs):
            continue
        metadata = docs[index - 1].metadata
        if metadata.get("page") is not None:
            pages.add(metadata["page"])
        for image in metadata.get("images_info", []):
            if image.get("title"):
                images.setdefault((image.get("image_path"), image.get("page")), image)
    return {"answer": answer, "cite_pages": sorted(pages), "related_images": list(images.values())}
