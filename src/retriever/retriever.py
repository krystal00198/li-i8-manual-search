# -*- coding: utf-8 -*-


import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union, Any

#这里（ABC）是Abstract Base Class，意思是“抽象基类”。
# 它用来定义规则/接口，不是直接拿来检索的具体实现。
class BaseRetriever(ABC):
    def __init__(self,  docs: str, retrieve: bool = False) -> None:
        super().__init__()
        self.docs = docs
        self.retrieve = retrieve

    @abstractmethod
    def retrieve_topk(self, query: str, topk=3):
        # 子类必须实现该方法 
        raise NotImplementedError
