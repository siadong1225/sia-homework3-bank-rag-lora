# -*- coding: utf-8 -*-
"""
方向A 第2步 · 从年报 PDF 提取文字、还原表格、切块并打标签。

切块口径（对齐课件 P25）：
    - 800 字一块、重合 120 字、尽量在句末收尾
    - 每块带四个标签：company / section / page / chunk_id
    - 表格按行切开，保留「科目 | 本期 | 上期」的行结构
    - 向量化文本 = "公司名 + 章节名" + 块正文（检索时才分得清是谁的数）

用法：
    python build_chunks.py
产物：
    data/chunks/chunks.jsonl   每行一个块
    data/chunks/tables.jsonl   每行一张还原后的表（方向B造数据也用）
"""
import os
import re
import json
import io
import sys
from pypdf import PdfReader

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "data", "bank_reports")
OUT = os.path.join(ROOT, "data", "chunks")
os.makedirs(OUT, exist_ok=True)

CHUNK_SIZE = 800
OVERLAP = 120
SENT_END = "。；;！？\n"

# 章节识别：中文年报常见的一级/二级标题
SECTION_PATTERNS = [
    (r"第[一二三四五六七八九十]+节[^\n]{0,30}", "section"),
    (r"[一二三四五六七八九十]+、[^\n]{2,20}", "subsection"),
    (r"\([一二三四五六七八九十]+\)[^\n]{2,20}", "subsub"),
]


def clean_text(s: str) -> str:
    s = s.replace("\u3000", " ").replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def guess_section(lines, idx):
    """从当前行往上找最近的章节标题。"""
    for j in range(idx, max(-1, idx - 60), -1):
        ln = lines[j].strip()
        if len(ln) > 40:
            continue
        for pat, _ in SECTION_PATTERNS:
            if re.match(pat, ln):
                return ln[:40]
    return ""


def is_table_line(ln: str) -> bool:
    """粗判表格行：含多个空白分隔的数字列，或有 | 分隔。"""
    if "|" in ln and ln.count("|") >= 2:
        return True
    parts = re.split(r"\s{2,}", ln.strip())
    if len(parts) >= 3:
        nums = sum(1 for p in parts if re.search(r"\d", p))
        if nums >= 2:
            return True
    return False


def extract_pdf(path):
    """返回 (逐页文本列表, 逐页表格行列表)。"""
    rd = PdfReader(path)
    pages_txt, page_tables = [], []
    for pno, page in enumerate(rd.pages, 1):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        txt = clean_text(txt)
        pages_txt.append(txt)
        trows = [ln.strip() for ln in txt.split("\n") if is_table_line(ln)]
        page_tables.append(trows)
    return pages_txt, page_tables


def split_into_chunks(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """按句末收尾滑窗切块。"""
    if len(text) <= size:
        return [text] if text.strip() else []
    out, start = [], 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = max(start + size // 2, end - 120)
            seg = text[start:end]
            # 在 cut..end 之间找最后一个句末
            pos = -1
            for ch in SENT_END:
                p = seg.rfind(ch, cut - start, len(seg))
                if p > pos:
                    pos = p
            if pos > 0:
                end = start + pos + 1
        chunk = text[start:end].strip()
        if chunk:
            out.append(chunk)
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return out


def main():
    manifest_path = os.path.join(SRC, "manifest.json")
    if not os.path.exists(manifest_path):
        print("先运行 download_reports.py")
        return
    manifest = json.load(open(manifest_path, encoding="utf-8"))

    chunks_f = open(os.path.join(OUT, "chunks.jsonl"), "w", encoding="utf-8")
    tables_f = open(os.path.join(OUT, "tables.jsonl"), "w", encoding="utf-8")
    cid = 0
    total_c = total_t = 0

    for fname, meta in manifest.items():
        path = os.path.join(SRC, fname)
        if not os.path.exists(path) or not meta.get("bytes"):
            continue
        name = meta["name"]
        print(f"[extract] {name} ...", flush=True)
        pages_txt, page_tables = extract_pdf(path)

        # 逐页切块，标签带公司/章节/页码
        for pno, ptext in enumerate(pages_txt, 1):
            if not ptext:
                continue
            lines = ptext.split("\n")
            section = guess_section(lines, 0)
            for piece in split_into_chunks(ptext):
                rec = {
                    "chunk_id": f"c{cid:06d}",
                    "company": name,
                    "code": meta["code"],
                    "section": section,
                    "page": pno,
                    "text": piece,
                    # 向量化文本：公司名+章节名+正文，消解「谁的数」
                    "embed_text": f"{name} {section} {piece}",
                    "source_pdf": fname,
                }
                chunks_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cid += 1
                total_c += 1

        # 表格按行还原（方向B造数据用）
        for pno, rows in enumerate(page_tables, 1):
            if not rows:
                continue
            # 连续表格行合并成一张表：每 3~40 行一组
            for i in range(0, len(rows), 20):
                grp = rows[i:i + 20]
                if len(grp) < 2:
                    continue
                rec = {
                    "company": name, "code": meta["code"], "page": pno,
                    "rows": grp, "source_pdf": fname,
                }
                tables_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_t += 1

    chunks_f.close()
    tables_f.close()
    print(f"\n完成：{total_c} 个文本块，{total_t} 张表格片段")
    print(f"  -> data/chunks/chunks.jsonl")
    print(f"  -> data/chunks/tables.jsonl")


if __name__ == "__main__":
    main()
