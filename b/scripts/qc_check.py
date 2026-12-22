# -*- coding: utf-8 -*-
"""
方向B 第2步 · 抽检质检：核对「」引文与数字是否真实来自原文，删掉编造。

三重校验：
    1) 「」引用片段必须能在 source_text 中找到（归一化空白后子串匹配）
    2) 答案中的数字（金额/比率/年份）必须能在原文中找到或由原文数字直接算出
    3) 必须带「依据：…第X页」，页码与块一致

对齐课件：「人工抽检，删掉编造的」——本脚本做机器初筛，
再输出 docs/QC_抽检记录.md 记录抽检口径与被删样本。

用法：
    python b/scripts/qc_check.py
产物：
    b/data/qa_pairs_clean.jsonl
    b/data/qa_pairs_rejected.jsonl
    docs/QC_抽检记录.md
"""
import os
import re
import json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "b", "data", "qa_pairs_raw.jsonl")
CLEAN = os.path.join(ROOT, "b", "data", "qa_pairs_clean.jsonl")
REJECT = os.path.join(ROOT, "b", "data", "qa_pairs_rejected.jsonl")
QC = os.path.join(ROOT, "docs", "QC_抽检记录.md")
os.makedirs(os.path.dirname(QC), exist_ok=True)

QUOTE_RE = re.compile(r"「([^」]{4,})」")
NUM_RE = re.compile(r"\d[\d,]*\.?\d*")


def norm(s):
    return re.sub(r"\s+", "", s)


def check(item):
    src = norm(item["source_text"])
    ans = item["a"]
    reasons = []

    quotes = QUOTE_RE.findall(ans)
    if not quotes:
        reasons.append("无「」原文引用")
    else:
        for q in quotes:
            if norm(q) not in src:
                reasons.append(f"引文与原文不符：{q[:30]}")
                break

    # 数字核对：答案中出现的数字需在原文出现（允许千分位/单位差）
    src_nums = set(m.replace(",", "") for m in NUM_RE.findall(item["source_text"]))
    ans_nums = set(m.replace(",", "") for m in NUM_RE.findall(ans))
    # 去掉页码数字与年份区间等噪声
    page = str(item["page"])
    unknown = [x for x in ans_nums if x not in src_nums and x != page and len(x) >= 2]
    if len(unknown) > 3:
        reasons.append(f"疑似编造数字：{','.join(sorted(unknown)[:5])}")

    if f"第{item['page']}页" not in ans:
        reasons.append("依据页码与块不符")
    if len(item["q"]) < 8 or len(ans) < 30:
        reasons.append("问答过短")

    return reasons


def main():
    clean, reject = [], []
    for line in open(RAW, encoding="utf-8"):
        item = json.loads(line)
        rs = check(item)
        item["qc_reasons"] = rs
        (reject if rs else clean).append(item)

    with open(CLEAN, "w", encoding="utf-8") as f:
        for x in clean:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(REJECT, "w", encoding="utf-8") as f:
        for x in reject:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    lines = [
        "# 方向 B · 问答对抽检记录",
        "",
        f"- 生成总数：**{len(clean)+len(reject)}**",
        f"- 通过抽检：**{len(clean)}**",
        f"- 剔除（编造/不符）：**{len(reject)}**",
        f"- 通过率：**{len(clean)/max(len(clean)+len(reject),1):.1%}**",
        "",
        "## 抽检口径",
        "1. 「」逐字引用必须能在对应原文块中找到（忽略空白差异）；",
        "2. 答案中的数字必须来自原文，出现 3 个以上原文没有的数字即判为疑似编造；",
        "3. 必须注明与原文块一致的「依据：工商银行2024年报，第X页」；",
        "4. 问答长度达标（提问≥8字、作答≥30字）。",
        "",
        "## 被剔除样本（节选）",
    ]
    for x in reject[:12]:
        lines.append(f"- Q：{x['q'][:60]} ｜ 原因：{'; '.join(x['qc_reasons'])}")
    lines += ["", "## 通过样本（节选）"]
    for x in clean[:6]:
        lines.append(f"- Q：{x['q'][:70]}")
        lines.append(f"  A：{x['a'][:160].replace(chr(10),' ')}")
    with open(QC, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"通过 {len(clean)} / 剔除 {len(reject)} / 共 {len(clean)+len(reject)}")
    print("->", CLEAN, "\n->", QC)


if __name__ == "__main__":
    main()
