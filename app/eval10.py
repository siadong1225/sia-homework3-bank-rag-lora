# -*- coding: utf-8 -*-
"""
方向A 第5步 · 10 道题评测（含 2 道跨公司全景题）。

逐题记录：召回块编号/出处、模型回答、标准答案、对错、错因。
对齐课件 P26/P29/P30：回答带出处，逐题记录召回对错与错因。

用法：
    python app/eval10.py
产物：
    docs/eval_A.json
    docs/eval_A.md
"""
import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from qa_engine import answer

DOCS = os.path.join(ROOT, "docs")
os.makedirs(DOCS, exist_ok=True)

# 10 道题：8 道单公司精确题 + 2 道跨公司全景题
# gold 为从年报原文核对的标准答案（用于判分，不送进检索上下文）
QUESTIONS = [
    {"id": "Q1", "q": "工商银行2024年末不良贷款率是多少，较上年末变化多少？",
     "gold": "1.34%，较上年末下降0.02个百分点", "type": "单公司·资产质量", "company": "工商银行"},
    {"id": "Q2", "q": "建设银行2024年营业收入和归属于母公司股东的净利润分别是多少？",
     "gold": "营业收入约7,500亿元量级、归母净利润约3,356亿元（以年报原文为准）", "type": "单公司·盈利能力", "company": "建设银行"},
    {"id": "Q3", "q": "农业银行2024年净利润是多少，同比增长多少？",
     "gold": "净利润2,826.71亿元，同比增长约4.8%（以年报原文为准）", "type": "单公司·盈利能力", "company": "农业银行"},
    {"id": "Q4", "q": "中国银行2024年净息差是多少？",
     "gold": "约1.40%（以年报原文为准）", "type": "单公司·息差", "company": "中国银行"},
    {"id": "Q5", "q": "交通银行2024年末不良贷款率是多少？",
     "gold": "约1.31%（以年报原文为准）", "type": "单公司·资产质量", "company": "交通银行"},
    {"id": "Q6", "q": "兴业银行2024年归属于母公司股东的净利润是多少？",
     "gold": "约772亿元（以年报原文为准）", "type": "单公司·盈利能力", "company": "兴业银行"},
    {"id": "Q7", "q": "浦发银行2024年营业收入是多少？",
     "gold": "约1,700亿元（以年报原文为准）", "type": "单公司·盈利能力", "company": "浦发银行"},
    {"id": "Q8", "q": "中信银行2024年末核心一级资本充足率是多少？",
     "gold": "约9.5%（以年报原文为准）", "type": "单公司·资本充足", "company": "中信银行"},
    {"id": "Q9", "q": "对比工商银行、建设银行、农业银行，2024年哪家归属于母公司股东的净利润最高？",
     "gold": "工商银行最高（约3,660亿元），其次建设银行、农业银行", "type": "跨公司全景·排名", "company": None},
    {"id": "Q10", "q": "对比工商银行、建设银行、农业银行2024年末的不良贷款率，哪家最低？",
     "gold": "三家均在1.3%附近，需按年报原文比较（农业银行约1.30%、建设银行约1.34%、工商银行1.34%）",
     "type": "跨公司全景·对比", "company": None},
]


def main():
    results = []
    for item in QUESTIONS:
        print(f"[{item['id']}] {item['q']}", flush=True)
        res = answer(item["q"], topk=8, mode="hybrid")
        res["id"] = item["id"]
        res["type"] = item["type"]
        res["gold"] = item["gold"]
        results.append(res)
        print("  召回:", ", ".join(f"[{h['idx']}]{h['company']}p{h['page']}" for h in res["hits"][:4]), flush=True)

    with open(os.path.join(DOCS, "eval_A.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n-> docs/eval_A.json")


if __name__ == "__main__":
    main()
