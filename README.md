# 理想 i8 用户手册检索

这个项目将理想 i8 用户手册 PDF 转成可检索的中文文本。TF-IDF 和 BM25 返回匹配的片段、章节和 PDF 页码，方便回到原手册查看操作说明及插图。

当前本地验证使用 macOS 和 Python 3.12。验证用 PDF 为[理想 i8 官网手册](https://manuals.lixiang.com/zh-cn/W022025ULTRA/20261023170648/index.html)的网页离线版，封面标注版本号 `20261023170648`。该版本共 635 页，目录之后的 632 页生成了 849 个文本片段和 618 张独立插图。

## 本地运行

在包含 `build_i8_knowledge.py` 的目录运行以下命令。文本检索使用本地 PDF 和索引，无需 API 密钥、模型权重或数据库。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-text.txt
```

将带有网页版本号、前三页为目录且文字可选中的理想 i8 官网网页离线版 PDF 放到 `data/Lixiang_i8_Manual.pdf`，然后构建索引。

```sh
python build_i8_knowledge.py
```

脚本将正文和分块写到 `data/processed_docs_lixiang_i8/`，将插图写到 `data/saved_images_lixiang_i8/`，将索引写到 `data/saved_index_lixiang_i8/`。更换手册后重新运行即可更新这些文件。

运行下面的示例，查看充电相关内容和实际 PDF 页码。

```sh
python - <<'PY'
from src.retriever.tfidf_retriever import TFIDF

retriever = TFIDF(docs=None, retrieve=True)
for result in retriever.retrieve_topk("理想 i8 充电", topk=3):
    print(f"PDF 第 {result.metadata['page']} 页 · {result.metadata['title']}")
    print(result.page_content[:120].replace("\n", " "))
PY
```

## 项目范围

这个版本提供 PDF 解析、TF-IDF 和 BM25 文本检索。模型问答、向量检索、训练和评估属于后续工作。

## 仓库文件

仓库包含源码、说明和依赖清单。手册 PDF、生成的文本和插图、索引、日志、数据库和模型权重由本地准备，已通过 `.gitignore` 排除。
