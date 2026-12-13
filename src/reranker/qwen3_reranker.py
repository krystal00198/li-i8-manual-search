# -*- coding: utf-8 -*-


import warnings
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from langchain_core.documents import Document
warnings.filterwarnings("ignore")


class Qwen3ReRanker(object):
    def __init__(self, model_path, max_length=4096):
        # 加载 rerank 模型

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
        self.model = AutoModelForCausalLM.from_pretrained(model_path).cuda().eval()

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.max_length = max_length 

        prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)
                
        self.task = 'Given a web search query, retrieve relevant passages that answer the query'

 #将任务说明、问题和文档拼成一段模型输入文本，这里是格式模版
    def format_instruction(self, instruction, query, doc):
        if instruction is None:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction,query=query, doc=doc)
        return output
    #pairs--> "拼接好的任务说明 + query + 当前文档"
    # 把当前的“问题 + 文档”文本交给 Qwen3，算出相关性分数，并保存该分数。
    #process_inputs() 的工作是将人类可读的文本转换成模型可读的数据
    #将前面拼好的文本 pairs，转换为 Qwen3 模型可以在 GPU 上计算的 PyTorch 张量。
    #padding=false -->暂时不补齐长度
    #truncation--> 如果文本太长，超过最大token数，就截断较长的内容。
    def process_inputs(self, pairs):
        inputs = self.tokenizer(
            #longest_first-->Hugging Face tokenizer 规定的一种截断策略名称。Tokenizer 看到这个值，就知道该采用哪种截断规则。
            #当输入文本 token 太长、超过 max_length 时，优先从较长的序列中删除 token。
            pairs, padding=False, truncation='longest_first',

            #这是在给 prefix 和 suffix 预留 token 空间。
            return_attention_mask=False, max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        #prefix_tokens-->提供系统级指令，强制规定任务
        #ele-->提供实际要判断的数据(任务说明 + 用户问题 + 当前候选文档)
        #suffix_tokens-->把对话切换到 assistant 的回答位置，告诉模型：（现在轮到你回答了。）
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
            
            #"pt" 是字符串，代表 PyTorch。它要求 tokenizer 不要返回普通 Python 列表，
            # self.tokenizer.pad-->将前面处理好的 token 数据进行补齐（padding），并转换为 PyTorch 张量。
        inputs = self.tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=self.max_length)
        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)
        return inputs


   #这段核心思想：让 Qwen3 读完「问题 + 文档」-->看模型下一步更倾向输出：yes 还是 no
   #把 yes 的相对概率当作相关性分数
   #@torch这个是一个装饰器，作用是下面的 compute_logits() 只做推理，不需要训练模型。这里附加的规则是：PyTorch 不要记录这些计算过程来训练模型。
    @torch.no_grad()

    def compute_logits(self, inputs, **kwargs):
        #**inputs表示把字典拆成关键字参数。
        #等价于self.model(input_ids=inputs["input_ids"],attention_mask=inputs["attention_mask"],)
        #：表示全部； -1表示最后一个；=>[:,-1,:]表示所有输入样本都保留；只取每条输入的最后一个token位置；保留这个位置对词表中所有token的分数
        batch_scores = self.model(**inputs).logits[:, -1, :]
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    def rank(self, query, candidate_docs, topk=10):
        # 输入文档对，返回每一对(query, doc)的相关得分，并从大到小排序
        """
        queries = [query] * len(candidate_docs)
        documents = [doc.page_content for doc in candidate_docs]

        # 如果显存不足, 可以改为单条预测
        """
        scores = []
        for docc in candidate_docs:
            documents = [docc.page_content]
            queries = [query]

            # zip() 按相同位置把两个列表配对。
            #再将任务说明、问题和文档拼成一段模型输入文本
            #pairs = ["拼接好的任务说明 + query + 当前文档"]
            pairs = [self.format_instruction(self.task, query, doc) for query, doc in zip(queries, documents)]

            # Tokenize the input texts
            inputs = self.process_inputs(pairs)
            score = self.compute_logits(inputs)
            scores.append(score)

        #pairs = [self.format_instruction(self.task, query, doc) for query, doc in zip(queries, documents)]

        ## Tokenize the input texts
        #inputs = self.process_inputs(pairs)
        #scores = self.compute_logits(inputs)
    #数据流：candidate_docs+ scores-->zip配对[分数，文档]-->按分数倒叙排序-->相关性由高到低的文档
    #-->[:topk]-->最相关的top k文档--> return response


        response = [
            doc
            for score, doc in sorted(
                #key=lambda x: x[0]--》指定排序时看每个元组的第一个元素
                #reverse=True--》表示倒序排序，也就是分数从高到低：
                zip(scores, candidate_docs), reverse=True, key=lambda x: x[0]
            )
            #是列表切片，取前 topk 篇。
            ][:topk]
        return response


if __name__ == "__main__":
    qwen3_reranker = "./models/Qwen3-Reranker-4B"
    bge_rerank = Qwen3ReRanker(qwen3_reranker)
    query = "今天天气怎么样"
    docs = ["你好", "今天天气不错", "今天有雨吗"]
    docs = [Document(page_content=doc, metadata={}) for doc in docs]
    response = bge_rerank.rank(query, docs)
    print(response)
