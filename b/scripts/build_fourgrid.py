# -*- coding: utf-8 -*-
"""
方向B 第3步 · 构建四格对照数据（对齐课件 P102–P121）。

四格 = 训练事实 × (原题 / 换问法)  +  未训练事实 × (原题 / 换问法)
用来看清 SFT/LoRA 的「能与界」：
    - 训练事实·原题：记住了没有
    - 训练事实·换问法：是真学会了还是死记硬背
    - 未训练事实·原题/换问法：能不能泛化到没背过的事实（通常 0%）

产物：
    b/data/train_sft.jsonl        LoRA 训练集（仅训练事实，含原题 + 换问法）
    b/data/eval_fourgrid.jsonl    四格冻结评测集
    b/data/fourgrid_meta.json     分组说明
"""
import os
import re
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "app"))
from qa_engine import call_llm

CLEAN = os.path.join(ROOT, "b", "data", "qa_pairs_clean.jsonl")
OUT = os.path.join(ROOT, "b", "data")
N_TRAIN = 100  # 冻结的训练事实数


def para_question(q):
    """换问法：只改问法不改答案，要求保留全部限定条件。"""
    prompt = (
        "把下面这个银行财报提问换一种问法，语义和所有限定条件（年份、口径、指标）必须完全不变，"
        "只改变措辞/句式。只输出改写后的这一句问题，不要任何解释：\n\n" + q
    )
    return call_llm(prompt, system="你是严谨的问句改写助手，只输出改写后的问题。", max_tokens=120).strip()


def key_numbers(a):
    """从标准答案里抽取关键数字作为判分依据（去掉页码/年份噪声）。"""
    nums = set(re.findall(r"\d[\d,]*\.?\d*", a))
    return sorted(n.replace(",", "") for n in nums if len(n.replace(",", "")) >= 2)


def main():
    items = [json.loads(l) for l in open(CLEAN, encoding="utf-8")]
    items = items[:N_TRAIN + 18]
    train = items[:N_TRAIN]
    held = items[N_TRAIN:]

    print("为四格评测生成换问法…", flush=True)
    all_eval = []
    for grp, rows in [("train", train), ("heldout", held)]:
        for i, x in enumerate(rows, 1):
            pq = para_question(x["q"])
            if not pq or pq == x["q"]:
                pq = "请说明：" + x["q"]
            gold = x["a"]
            base = {"fact_id": f"{grp}_{i:03d}", "group": grp, "company": x["company"],
                    "page": x["page"], "gold": gold, "key_numbers": key_numbers(gold)}
            all_eval.append({**base, "cell": "train_orig" if grp == "train" else "held_orig", "q": x["q"]})
            all_eval.append({**base, "cell": "train_para" if grp == "train" else "held_para", "q": pq})
            if i % 25 == 0:
                print(f"  {grp} {i}/{len(rows)}", flush=True)

    # 训练集：只用训练事实的【原题】。换问法只用于评测，才能测出
    # 「真理解 vs 死记硬背」（对齐课件 P338：训练事实×原题 100%、×换问法 78%）
    with open(os.path.join(OUT, "train_sft.jsonl"), "w", encoding="utf-8") as f:
        for x in train:
            f.write(json.dumps({"instruction": x["q"], "output": x["a"]}, ensure_ascii=False) + "\n")

    with open(os.path.join(OUT, "eval_fourgrid.jsonl"), "w", encoding="utf-8") as f:
        for e in all_eval:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    meta = {
        "train_facts": len(train),
        "heldout_facts": len(held),
        "cells": {
            "train_orig": "训练事实 × 原题（记忆）",
            "train_para": "训练事实 × 换问法（是否真理解）",
            "held_orig": "未训练事实 × 原题（泛化）",
            "held_para": "未训练事实 × 换问法（泛化上限）",
        },
        "train_records": len(train),
        "eval_records": len(all_eval),
    }
    with open(os.path.join(OUT, "fourgrid_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("完成：", meta)


if __name__ == "__main__":
    main()
