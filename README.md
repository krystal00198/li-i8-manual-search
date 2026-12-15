# 理想 i8 用户手册问答

将理想 i8 手册 PDF 转成可检索的中文文本。建库后，可通过 BM25、TF-IDF 和 FAISS 召回片段，再用重排模型和本地语言模型生成回答。回答附带引用的 PDF 页码和相关插图路径。

## 准备手册和 Python 环境

需要 Python 3.12 及[理想 i8 官网手册](https://manuals.lixiang.com/zh-cn/W022025ULTRA/20261023170648/index.html)的网页离线版 PDF。PDF 需要有可选中的文字、带网页版本号的封面，以及前三页目录。将文件放到 `data/Lixiang_i8_Manual.pdf`。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rag.txt
python build_index.py
```

第一次建库需要下载默认嵌入模型 `BAAI/bge-small-zh-v1.5`。首次问答会下载重排模型 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`。两个模型默认在 CPU 上运行。验证用手册版本 `20261023170648` 共 635 页，生成 849 个文本片段和 618 张独立插图。

正文、分块和插图写入 `data/processed_docs_lixiang_i8/` 与 `data/saved_images_lixiang_i8/`。文本和向量索引位于 `data/saved_index_lixiang_i8/`。默认问答使用本地 FAISS 索引文件。更换手册或嵌入模型后，再运行一次 `python build_index.py`。

## 启动模型并提问

问答客户端使用 OpenAI 兼容的 `/v1/chat/completions` 接口。默认配置连接本机 Ollama 的 `http://127.0.0.1:11434/v1` 和 `qwen2.5:1.5b` 模型。安装 [Ollama](https://ollama.com/download) 后，在模型服务所在的终端启动 `ollama serve`，在项目终端运行：

```sh
ollama pull qwen2.5:1.5b
python infer.py "预约充电时，在设定的开始时间未插入充电枪，多久内插枪能立即开始充电？"
```

Apple 芯片 Mac 也可以用 [MLX LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md)。本地端到端验证使用了这个方式。模型服务使用独立的 Python 环境：

```sh
python3.12 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install mlx-lm
.venv-mlx/bin/mlx_lm.server --host 127.0.0.1 --port 18765 \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit
```

保留模型服务的终端，在另一个终端进入项目目录，使用 RAG 环境提问：

```sh
source .venv/bin/activate
I8_CHAT_BASE_URL=http://127.0.0.1:18765/v1 \
  I8_CHAT_MODEL=mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  python infer.py "预约充电时，在设定的开始时间未插入充电枪，多久内插枪能立即开始充电？"
```

不带问题运行 `python infer.py` 可进入交互模式。输出包含中文回答、引用的 PDF 页码和相关插图。手册片段不足以作答时，返回「无答案」。

如需换用其他服务或模型，可参考 `config.example.sh` 设置环境变量。非本机的兼容服务需要通过环境变量提供 `I8_CHAT_API_KEY`，问答时会把检索到的片段发给该服务。默认本机服务在模型下载完成后可离线运行问答。

| 环境变量 | 用途 |
| --- | --- |
| `I8_DATA_DIR` | 可选的本地数据根目录，默认是项目的 `data/`。手册文件名保持为 `Lixiang_i8_Manual.pdf` |
| `I8_EMBEDDING_MODEL` | Hugging Face 嵌入模型 ID 或本地模型目录 |
| `I8_RERANKER_MODEL` | Hugging Face 文档重排模型 ID 或本地模型目录 |
| `I8_MODEL_DEVICE` | 嵌入和重排设备，默认 `cpu` |
| `I8_CHAT_BASE_URL`、`I8_CHAT_MODEL` | 兼容接口地址和模型名称 |

## 只用文本检索

如果只想查关键词和 PDF 页码，可以安装 `requirements-text.txt`，运行 `python build_i8_knowledge.py`。这个入口只需要 PDF，无需模型服务。

```sh
python - <<'PY'
from src.retriever.tfidf_retriever import TFIDF

retriever = TFIDF(docs=None, retrieve=True)
for result in retriever.retrieve_topk("理想 i8 充电", topk=3):
    print(f"PDF 第 {result.metadata['page']} 页 · {result.metadata['title']}")
    print(result.page_content[:120].replace("\n", " "))
PY
```

## 可选的数据库和实验脚本

默认的建库和问答不依赖 MongoDB、Milvus、云 API 或微调检查点。若要运行原有的混合检索、语义分块和模型评估实验，请另建环境参考 `requirements.txt`，其中包含 CUDA 和 vLLM 相关依赖。

- **MongoDB 和 Milvus** 使用 `config.example.sh` 中的 `MONGO_*` 与 `I8_MILVUS_URI` 配置。先启动 MongoDB。Milvus 默认使用理想 i8 索引目录下的本地数据库文件，也可通过 `I8_MILVUS_URI` 指向单独启动的 Milvus 服务。建立基础知识库后，`python -m src.retriever.milvus_retriever` 会写入理想 i8 文档并重建对应的 Milvus 集合。
- **语义分块服务** 需要 `models/AI-ModelScope/m3e-small` 模型。用 `python -m src.server.semantic_chunk` 启动，客户端默认访问 `127.0.0.1:6000`。
- **训练数据和评估** 使用 `src/gen_qa/run.py`、`generate_sft_data.py` 和 `final_score.py`。先准备理想 i8 文本、独立的实验依赖和模型服务。问答数据、重排数据和生成数据分别保存在 `qa_pairs_lixiang_i8/`、`rerank_data_lixiang_i8/` 和 `summary_data_lixiang_i8/`。模型下载脚本 `models/download.sh` 供这些实验使用。此次端到端验证覆盖默认 FAISS 问答流程。

GitHub 仓库只需源码和示例配置。真实密钥、`config.ini`、`.env`、手册 PDF、生成的知识库、数据库文件和模型权重由本地保管。索引包含本地 Python 序列化数据，应使用自己从手册构建的版本。
