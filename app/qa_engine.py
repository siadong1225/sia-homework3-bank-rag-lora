# -*- coding: utf-8 -*-
"""
方向A 问答引擎 · 检索 top-k 块 → DeepSeek 只依据这些块带出处回答。

对齐课件 P14/P26：
    - top-k 拼进上下文 + 问题原文一起送模型 → 带引用回答
    - 回答每句带 [编号]，点编号回到原文
    - 库里没有就如实说「材料未涉及」，不编造

密钥从桌面演示目录 .env 读取（不落盘、不打印）。
"""
import os
import sys
import json
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "index"))
from retriever import Retriever

ENV = r"C:\Users\15359\Desktop\固收晨报演示\.env"
CHAT_URL = "https://api.deepseek.com/v1/chat/completions"


def load_token():
    if not os.path.exists(ENV):
        return ""
    for raw in open(ENV, encoding="utf-8"):
        line = raw.strip()
        if line.startswith("ANTHROPIC_AUTH_TOKEN="):
            return line.split("=", 1)[1].strip()
    return ""


TOKEN = load_token()


def call_llm(prompt, system="你是严谨的财报问答助手，只依据给定材料回答，绝不编造数字。", max_tokens=900):
    body = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        CHAT_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + TOKEN},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        out = json.load(r)
    return out["choices"][0]["message"]["content"]


def build_context(hits):
    lines = []
    for idx, (score, d) in enumerate(hits, 1):
        lines.append(
            f"[{idx}] 公司：{d['company']}｜章节：{d['section'] or '正文'}｜页码：第{d['page']}页｜块号：{d['chunk_id']}\n"
            f"{d['text']}\n"
        )
    return "\n".join(lines)


def answer(question, topk=8, mode="hybrid", company=None, refine=False):
    """
    返回 dict：
        question / mode / company / hits(带出处) / answer(带[编号]) / cites
    """
    r = Retriever()
    q = question
    refine_note = ""
    if refine:
        # 问题侧：LLM 精炼长口语问题，洗掉铺垫（课件 P34 路1）
        q = call_llm(
            "把下面这个提问精炼成一句干净的财报检索问题，只保留真正要问的指标/公司/年份，删掉所有铺垫和闲聊，只输出这一句：\n\n" + question,
            max_tokens=120,
        ).strip()
        refine_note = q

    hits = r.search(q, topk=topk, company=company, mode=mode)
    ctx = build_context(hits)
    prompt = (
        "下面是从 2024 年上市银行年报中检索出的原文片段。请只依据这些片段回答问题，"
        "不要使用任何外部知识，不要编造数字。\n"
        "要求：\n"
        "1) 先给结论，再逐条说明依据；\n"
        "2) 每个结论/数字后面用 [编号] 标注来自哪一块，编号必须真实存在；\n"
        "3) 如果片段里没有所需信息，明确写「材料未涉及」，不要猜；\n"
        "4) 涉及金额时保留原文单位（亿元/万元/元）与口径（合并/母公司）。\n\n"
        f"【检索片段】\n{ctx}\n"
        f"【问题】{question}\n\n请作答："
    )
    ans = call_llm(prompt)
    return {
        "question": question,
        "refined_query": refine_note,
        "mode": mode,
        "company": company or r.detect_company(question),
        "hits": [{"idx": i + 1, "score": round(s, 4), **d} for i, (s, d) in enumerate(hits)],
        "answer": ans,
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "工商银行2024年不良贷款率是多少？"
    res = answer(q)
    print("Q:", res["question"])
    print("锁定公司:", res["company"])
    print("\n召回块：")
    for h in res["hits"]:
        print(f"  [{h['idx']}] {h['company']} p{h['page']} {h['chunk_id']}")
    print("\n回答：\n", res["answer"])
