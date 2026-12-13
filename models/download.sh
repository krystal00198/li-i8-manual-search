#!/usr/bin/env bash
set -euo pipefail

model_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for model in \
    AI-ModelScope/m3e-small \
    BAAI/bge-m3 \
    BAAI/bge-reranker-v2-m3 \
    maidalun/bce-embedding-base_v1 \
    Jerry0/text2vec-base-chinese \
    Qwen/Qwen3-Embedding-0.6B \
    Qwen/Qwen3-Reranker-0.6B \
    Qwen/Qwen3-Reranker-4B
do
    modelscope download --model "$model" --cache_dir "$model_dir"
done
