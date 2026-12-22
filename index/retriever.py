# -*- coding: utf-8 -*-
"""
方向A 检索器 · 向量余弦 + BM25 双通道 + RRF 融合。

对外接口：
    Retriever().search(query, topk=8, company=None, mode="hybrid")
    mode: "vector" | "bm25" | "hybrid"
返回：[(score, doc_dict), ...]，doc_dict 含 chunk_id/company/section/page/text
"""
import os
import math
import pickle
from collections import defaultdict

from build_index import tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX = os.path.join(ROOT, "index", "inverted.pkl")


class Retriever:
    def __init__(self, path=INDEX):
        with open(path, "rb") as f:
            p = pickle.load(f)
        self.docs = p["docs"]
        self.inv = p["inv"]
        self.idf = p["idf"]
        self.norm = p["norm"]
        self.doc_len = p["doc_len"]
        self.avgdl = p["avgdl"]
        self.k1 = p["k1"]
        self.b = p["b"]
        self.N = p["N"]

    def vector_scores(self, query, company=None):
        """余弦相似度：query 与文档共享 token 的 TF-IDF 点积 / 文档范数。"""
        toks = tokenize(query)
        qtf = defaultdict(int)
        for t in toks:
            qtf[t] += 1
        scores = defaultdict(float)
        for t, c in qtf.items():
            if t not in self.inv:
                continue
            w = self.idf[t]
            qw = (1.0 + math.log(c)) * w
            for i, dfc in self.inv[t].items():
                if company and self.docs[i]["company"] != company:
                    continue
                dw = (1.0 + math.log(dfc)) * w
                scores[i] += qw * dw
        # 文档已 L2 归一化，query 归一化为了分数可读
        qnorm = math.sqrt(sum(((1.0 + math.log(c)) * self.idf[t]) ** 2
                              for t, c in qtf.items() if t in self.idf)) or 1.0
        return {i: s / (self.norm[i] * qnorm) for i, s in scores.items()}

    def bm25_scores(self, query, company=None):
        """标准 BM25。"""
        toks = tokenize(query)
        qtf = defaultdict(int)
        for t in toks:
            qtf[t] += 1
        scores = defaultdict(float)
        k1, b, avgdl = self.k1, self.b, self.avgdl
        for t, c in qtf.items():
            if t not in self.inv:
                continue
            w = self.idf[t]
            for i, dfc in self.inv[t].items():
                if company and self.docs[i]["company"] != company:
                    continue
                dl = self.doc_len[i]
                denom = dfc + k1 * (1 - b + b * dl / avgdl)
                scores[i] += w * (dfc * (k1 + 1)) / denom
        return dict(scores)

    @staticmethod
    def _topk(scores, k):
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    @property
    def companies(self):
        return sorted({d["company"] for d in self.docs})

    def detect_companies(self, query):
        """检出问句里点名的所有银行（含简称）。"""
        hits = [c for c in self.companies if c in query]
        alias = {"招行": "招商银行", "工行": "工商银行", "建行": "建设银行",
                 "农行": "农业银行", "中行": "中国银行", "交行": "交通银行",
                 "兴业": "兴业银行", "浦发": "浦发银行", "中信": "中信银行",
                 "民生": "民生银行", "上海银行": "上海银行", "北京银行": "北京银行"}
        for a, full in alias.items():
            if a in query and full in self.companies and full not in hits:
                hits.append(full)
        return list(dict.fromkeys(hits))

    def detect_company(self, query):
        """公司名强锚：问句里点名了某一家银行就锁定它（课件 P26「公司名是最强的锚」）。"""
        hits = self.detect_companies(query)
        return hits[0] if len(hits) == 1 else None

    def search(self, query, topk=8, company=None, mode="hybrid", pool=60):
        """
        hybrid 用 RRF（Reciprocal Rank Fusion）融合两路，
        先各取 pool 块再融合，避免两路量纲不同。
        company=None 时自动检测公司名强锚；跨公司全景题不锁定，按公司分组取候选。
        """
        if company is None:
            company = self.detect_company(query)

        if mode == "vector":
            ranked = self._topk(self.vector_scores(query, company), topk)
            return [(s, self.docs[i]) for i, s in ranked]
        if mode == "bm25":
            ranked = self._topk(self.bm25_scores(query, company), topk)
            return [(s, self.docs[i]) for i, s in ranked]

        v = self._topk(self.vector_scores(query, company), pool)
        bm = self._topk(self.bm25_scores(query, company), pool)
        rrf = defaultdict(float)
        for rank, (i, _) in enumerate(v, 1):
            rrf[i] += 1.0 / (60 + rank)
        for rank, (i, _) in enumerate(bm, 1):
            rrf[i] += 1.0 / (60 + rank)

        # 跨公司全景题：优先在问句点名的公司里分组各取最强，保证每家都被覆盖
        is_panorama = ("哪些银行" in query or "哪家" in query or "对比" in query
                       or "比较" in query or "排名" in query or "各银行" in query)
        named = self.detect_companies(query)
        if company is None and is_panorama and len(named) >= 2:
            buckets = defaultdict(list)
            for i, s in rrf.items():
                co = self.docs[i]["company"]
                if co in named:
                    buckets[co].append((s, i))
            per = max(1, topk // len(named))
            picked = []
            for co in named:
                for s, i in sorted(buckets[co], key=lambda x: -x[0])[:per]:
                    picked.append((i, s))
            picked.sort(key=lambda x: -x[1])
            ranked = picked[:topk]
        elif company is None and is_panorama:
            buckets = defaultdict(list)
            for i, s in rrf.items():
                buckets[self.docs[i]["company"]].append((s, i))
            picked = []
            for co in sorted(buckets, key=lambda c: -buckets[c][0][0]):
                for s, i in sorted(buckets[co], key=lambda x: -x[0])[:2]:
                    picked.append((i, s))
            picked.sort(key=lambda x: -x[1])
            ranked = picked[:topk]
        else:
            ranked = sorted(rrf.items(), key=lambda x: -x[1])[:topk]
        return [(s, self.docs[i]) for i, s in ranked]


if __name__ == "__main__":
    r = Retriever()
    for q in ["招商银行营业收入和归母净利润", "工商银行不良贷款率", "2024年净息差"]:
        print("\nQ:", q)
        for s, d in r.search(q, topk=3):
            print(f"  [{s:.4f}] {d['company']} p{d['page']} {d['section'][:20]} | {d['text'][:70].replace(chr(10),' ')}")
