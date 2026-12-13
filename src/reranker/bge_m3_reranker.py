"""Cross-encoder reranking for query and manual passage pairs."""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class BGEM3ReRanker:
    def __init__(self, model_path, max_length=4096, *, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
        if self.device.startswith("cuda"):
            self.model.half()
        self.model.eval()
        self.max_length = min(max_length, self.tokenizer.model_max_length)

    def rank(self, query, candidate_docs, topk=10):
        if not candidate_docs:
            return []
        inputs = self.tokenizer(
            [(query, doc.page_content) for doc in candidate_docs],
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self.max_length,
        ).to(self.device)
        with torch.inference_mode():
            scores = self.model(**inputs).logits.reshape(-1).tolist()
        ranked = sorted(zip(scores, candidate_docs), reverse=True, key=lambda pair: pair[0])
        return [doc for _, doc in ranked[:topk]]
