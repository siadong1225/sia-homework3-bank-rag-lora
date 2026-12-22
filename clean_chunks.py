# -*- coding: utf-8 -*-
"""
方向A 第2.5步 · 清洗 PDF 字体编码损坏导致的乱码块。

部分银行年报 PDF 内嵌字体缺少 ToUnicode CMap（典型如招商银行 2024 年报），
pypdf 提取出的中文会落到藏文/缅文/埃塞俄比亚文等罕见 Unicode 区段。
这些乱码块既无法阅读也会污染检索，必须剔除。

判定：统计「非正常字符」比例——正常中文年报字符应落在
CJK 统一汉字、ASCII、全角标点、CJK 标点、常用符号区间；
超出这些区间的字符占比 > 8% 即判为乱码。

产物：data/chunks/chunks_clean.jsonl
"""
import json
import os
import collections

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "data", "chunks", "chunks.jsonl")
OUT = os.path.join(ROOT, "data", "chunks", "chunks_clean.jsonl")
THRESH = 0.08


def normal_char(c: str) -> bool:
    o = ord(c)
    if o < 0x80:                       # ASCII
        return True
    if 0x4E00 <= o <= 0x9FFF:          # CJK 统一汉字
        return True
    if 0x3400 <= o <= 0x4DBF:          # CJK 扩展A
        return True
    if 0x3000 <= o <= 0x303F:          # CJK 标点
        return True
    if 0xFF00 <= o <= 0xFFEF:          # 全角字符/标点
        return True
    if 0x2000 <= o <= 0x206F:          # 通用标点（含 – — ‘ ’ “ ”）
        return True
    if o in (0x00B0, 0x00D7, 0x00B1, 0x2212, 0x2264, 0x2265, 0x00A0, 0x2026, 0x00B7, 0x2103):
        return True
    return False


def weird_ratio(s: str) -> float:
    if not s:
        return 1.0
    bad = sum(1 for c in s if not normal_char(c))
    return bad / len(s)


def main():
    kept, dropped = 0, 0
    byco = collections.Counter()
    dropco = collections.Counter()
    with open(SRC, encoding="utf-8") as fin, open(OUT, "w", encoding="utf-8") as fout:
        for line in fin:
            d = json.loads(line)
            co = d["company"]
            byco[co] += 1
            if weird_ratio(d["text"]) > THRESH:
                dropped += 1
                dropco[co] += 1
                continue
            fout.write(json.dumps(d, ensure_ascii=False) + "\n")
            kept += 1
    print(f"保留 {kept} 块，剔除乱码 {dropped} 块")
    for co in byco:
        print(f"  {co}: 保留 {byco[co]-dropco[co]}/{byco[co]} (剔除 {dropco[co]})")
    print("->", OUT)


if __name__ == "__main__":
    main()
