# -*- coding: utf-8 -*-
"""
方向B 第1步 · 用大模型从年报原文生成「投资者提问 → 董秘作答」问答对。

对齐课件：
    - 选一家银行的一组财报（这里选工商银行 2024 年报）
    - 答案先结论、再「」引原文、注依据（公司 + 页码）
    - 每条问答对必须绑定原文块，供后续人工抽检删掉编造

用法：
    python b/scripts/gen_qa.py [条数，默认120]
产物：
    b/data/qa_pairs_raw.jsonl
"""
import os
import re
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "app"))
from qa_engine import call_llm

CHUNKS = os.path.join(ROOT, "data", "chunks", "chunks_clean.jsonl")
OUT = os.path.join(ROOT, "b", "data", "qa_pairs_raw.jsonl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

BANK = "工商银行"
# 高信息密度块：含数字+财报关键词，正文长度适中
KEY = re.compile(r"亿元|百万元|%|不良|息差|资本充足|净利润|营业收入|拨备|贷款|存款|ROE|ROA|分红|股息")


def pick_blocks(n):
    cands = []
    for line in open(CHUNKS, encoding="utf-8"):
        d = json.loads(line)
        if d["company"] != BANK:
            continue
        t = d["text"].strip()
        if not (180 <= len(t) <= 780):
            continue
        if not KEY.search(t):
            continue
        cands.append(d)
    # 均匀抽样（按页码打散），保证覆盖不同章节
    step = max(1, len(cands) // n)
    out = []
    i = 0
    while len(out) < n and i < len(cands):
        out.append(cands[min(i, len(cands) - 1)])
        i += step
    return out


def gen_one(d):
    prompt = (
        "你是银行投资者关系专家。下面是工商银行2024年度报告第{page}页的一段原文。\n"
        "请基于这段原文，拟一条「投资者提问 → 董秘作答」问答对。\n"
        "严格要求：\n"
        "1) 提问要像真实投资者关心的问题，具体、可核对，必须能从这段原文找到答案；\n"
        "2) 作答格式：先一句话给结论，再用「」逐字引用原文中的依据句，最后注明（依据：工商银行2024年报，第{page}页）；\n"
        "3) 只能使用原文里的数字与表述，绝不编造；若这段原文不适合出题，只输出 SKIP；\n"
        "4) 严格输出 JSON：{{\"q\":\"...\",\"a\":\"...\"}}，不要输出其它任何文字。\n\n"
        "【原文】\n{text}\n"
    ).format(page=d["page"], text=d["text"])
    raw = call_llm(prompt, system="你是严谨的银行财报问答对生成助手，只输出 JSON 或 SKIP。", max_tokens=500).strip()
    if raw == "SKIP" or not raw.startswith("{"):
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group())
    except Exception:
        return None
    if not obj.get("q") or not obj.get("a"):
        return None
    return {
        "company": BANK,
        "page": d["page"],
        "chunk_id": d["chunk_id"],
        "section": d["section"],
        "source_text": d["text"],
        "q": obj["q"].strip(),
        "a": obj["a"].strip(),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    blocks = pick_blocks(n)
    print(f"选用工商银行 {len(blocks)} 个高信息密度块，开始生成问答对…", flush=True)
    ok = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for i, d in enumerate(blocks, 1):
            item = gen_one(d)
            if item:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                ok += 1
            if i % 20 == 0:
                print(f"  已处理 {i}/{len(blocks)}，生成 {ok} 条", flush=True)
    print(f"完成：{ok} 条问答对 -> {OUT}")


if __name__ == "__main__":
    main()
