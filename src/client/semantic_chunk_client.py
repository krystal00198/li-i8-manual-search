# -*- coding: utf-8 -*-

import random
import json
import requests
import os
import pickle
from typing import List

from src.constant import clean_docs_path


URL = os.environ.get("I8_SEMANTIC_CHUNK_URL") or "http://127.0.0.1:6000/v1/semantic-chunks"


def request_semantic_chunk(sentences, group_size):
    headers = {
        "Content-Type":"application/json"
    }
    payload = json.dumps({
        "sentences": sentences,
        "group_size": group_size
    })
    try:
        response = requests.post(
            URL,
            headers=headers,
            data=payload,
            timeout=30,
        )
        response.raise_for_status()
        res = response.json()
        text = res["chunks"]
    except Exception as e:
        print(f"call reject failed:{e}")
        text = [sentences] if isinstance(sentences, str) else sentences
    return text


if __name__ == '__main__':
    with open(clean_docs_path, "rb") as stream:
        data = pickle.load(stream)
    index = random.sample(range(len(data)), min(10, len(data)))
    for idx in index:
        doc = data[idx].page_content
        res = request_semantic_chunk(doc, 10)
        print("="*100)
        for r in res:
            print(r)
            print("="*100)

