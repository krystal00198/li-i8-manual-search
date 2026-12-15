#!/usr/bin/env bash
# Copy this to the ignored .env file if you want local overrides, then source .env.
export I8_CHAT_BASE_URL="http://127.0.0.1:11434/v1"
export I8_CHAT_MODEL="qwen2.5:1.5b"
export I8_CHAT_API_KEY=""

# Optional overrides for the core pipeline.
# export I8_DATA_DIR="/path/to/local/i8-data"
# export I8_EMBEDDING_MODEL="BAAI/bge-small-zh-v1.5"
# export I8_RERANKER_MODEL="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
# export I8_MODEL_DEVICE="cpu"

# Optional settings for experimental scripts.
export DOUBAO_API_KEY=""
export DOUBAO_BASE_URL=""
export DOUBAO_MODEL_NAME=""
export MONGO_HOST="localhost"
export MONGO_PORT="27017"
export MONGO_DB_NAME="lixiang_i8"
export MONGO_USERNAME=""
export MONGO_PASSWORD=""
export MONGO_AUTH_SOURCE="admin"
# export I8_MILVUS_URI="http://127.0.0.1:19530"
# export I8_SEMANTIC_CHUNK_URL="http://127.0.0.1:6000/v1/semantic-chunks"
