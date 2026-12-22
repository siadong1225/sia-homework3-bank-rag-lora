# -*- coding: utf-8 -*-
"""
方向A 第3步 · 建双通道检索索引（向量 TF-IDF + BM25）。

纯 numpy + Python 倒排表实现，无 sklearn/scipy 依赖：
    - 中文按字符 bigram 切（财报专有名词、科目名天然适配）
    - 数字/百分比/年份整体保留为一个 token（"3,374.88" "62.60%" "2024"）
    - 向量通道：sublinear TF × IDF，L2 归一化，倒排累加算余弦
    - BM25 通道：k1=1.5, b=0.75，标准 BM25 打分
    - 倒排表持久化到 index/inverted.pkl，检索时毫秒级

对齐课件 P25/P34/P35：
    - 向量化文本 = "公司名 + 章节名" + 块正文（检索时i分得清是谁的数）
    - 向量管意思相近，BM25 管字面必须出现，两条并排跑

用法：
    python index/build_index.py
产物：
    index/inverted.pkl
"""
import os
import re
import json
import math
import pickle
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS = os.path.join(ROOT, "data", "chunks", "chunks_clean.jsonl")
OUT = os.path.join(ROOT, "index", "inverted.pkl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

NUM_RE = re.compile(r"\d[\d,]*\.?\d*%?")
WORD_RE = re.compile(r"[a-zA-Z]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str):
    """字符 bigram + 数字/英文整词，返回 token 列表。"""
    toks = []
    # 数字与百分比：整体保留，便于精确命中金额/比率/年份
    for m in NUM_RE.finditer(text):
        toks.append("N:" + m.group().replace(",", ""))
    # 英文缩写（ROE、AUM、PB、EPS 等）
    for m in WORD_RE.finditer(text):
        toks.append("W:" + m.group().lower())
    # 中文连续串 → 单字 + bigram
    for m in CJK_RE.finditer(text):
        seg = m.group()
        for c in seg:
            toks.append("C:" + c)
        for i in range(len(seg) - 1):
            toks.append("B:" + seg[i:i + 2])
    return toks


def build():
    docs = []
    with open(CHUNKS, encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    N = len(docs)

    # 倒排表：token -> {doc_idx: tf}
    inv = defaultdict(dict)
    doc_len = []
    for i, d in enumerate(docs):
        toks = tokenize(d["embed_text"])
        doc_len.append(len(toks))
        tf = defaultdict(int)
        for t in toks:
            tf[t] += 1
        for t, c in tf.items():
            inv[t][i] = c

    # IDF 与文档向量范数（向量通道）
    idf = {}
    norm = [0.0] * N
    for t, postings in inv.items():
        df = len(postings)
        w = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        idf[t] = w
        for i, c in postings.items():
            tfw = 1.0 + math.log(c)
            norm[i] += (tfw * w) ** 2
    norm = [math.sqrt(x) or 1.0 for x in norm]

    # 平均文档长度（BM25）
    avgdl = sum(doc_len) / max(N, 1)
    k1, b = 1.5, 0.75

    payload = {
        "docs": docs,
        "inv": dict(inv),
        "idf": idf,
        "norm": norm,
        "doc_len": doc_len,
        "avgdl": avgdl,
        "k1": k1,
        "b": b,
        "N": N,
    }
    with open(OUT, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    print(f"索引完成：{N} 块，{len(inv)} 个 token，avgdl={avgdl:.1f}")
    print("->", OUT)


if __name__ == "__main__":
    build()
