"""OpenAI-compatible chat client for querying the Li i8 manual."""

import os
from urllib.parse import urlsplit

from openai import DefaultHttpxClient, OpenAI

from src import constant

LLM_CHAT_PROMPT = """{context}

问题：{query}
只根据上面的理想 i8 用户手册片段，用简洁中文回答。
在答案末尾写出依据的片段编号，例如【1】或【1,2】。
如果片段无法回答该问题，只输出「无答案」。
"""


def request_chat(query, context, stream=False):
    is_local = urlsplit(constant.chat_base_url).hostname in {"localhost", "127.0.0.1", "::1"}
    api_key = os.environ.get("I8_CHAT_API_KEY")
    if not api_key and not is_local:
        raise ValueError("使用非本机模型服务时，请通过环境变量设置 I8_CHAT_API_KEY")
    client = OpenAI(
        api_key=api_key or "local",
        base_url=constant.chat_base_url,
        http_client=DefaultHttpxClient(trust_env=not is_local),
        timeout=120,
    )
    options = {
        "model": constant.chat_model,
        "messages": [
            {"role": "system", "content": "你根据提供的用户手册片段回答理想 i8 的问题。"},
            {"role": "user", "content": LLM_CHAT_PROMPT.format(context=context, query=query)},
        ],
        "max_tokens": 512,
        "temperature": 0,
    }
    if stream:
        return _stream_response(client, options)
    with client:
        completion = client.chat.completions.create(**options)
        return completion.choices[0].message.content or ""


def _stream_response(client, options):
    with client, client.chat.completions.create(**options, stream=True) as completion:
        yield from completion
