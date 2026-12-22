# -*- coding: utf-8 -*-
"""
方向A 第1步 · 从巨潮资讯下载上市银行年度报告全文 PDF。

用法：
    python download_reports.py --limit 12 --year 2024
    python download_reports.py --limit 12 --year 2024 --half   # 改下半年报

产物：
    data/bank_reports/<代码>_<简称>_<年份>年报.pdf
    data/bank_reports/manifest.json   （每份报告的来源URL、标题、日期）
说明：
    财报 PDF 不进 git 仓库（见 .gitignore），仓库里只保留本下载脚本。
"""
import os
import sys
import json
import time
import argparse
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "bank_reports")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)
from bank_list import BANKS

API = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
STATIC = "http://static.cninfo.com.cn/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
}


def query_report(code, name, column, org_prefix, year, half=False):
    """返回 (标题, 完整URL, 公告日期) 或 None。"""
    category = "category_bndbg_szsh" if half else "category_ndbg_szsh"
    import re as _re
    payload = {
        "pageNum": 1, "pageSize": 30, "column": column, "tabName": "fulltext",
        "plate": "", "stock": "", "searchkey": name,  # 用公司名搜，比猜 orgId 稳
        "secid": "", "category": category + ";", "trade": "",
        "seDate": f"{year}-01-01~{year+1}-06-30",
        "sortName": "", "sortType": "", "isHLtitle": "true",
    }
    s = requests.Session()
    s.headers.update(HEADERS)
    r = s.post(API, data=payload, timeout=30)
    r.raise_for_status()
    data = r.json()
    for a in data.get("announcements") or []:
        title = _re.sub(r"<[^>]+>", "", a.get("announcementTitle", ""))
        # 要全文，排除摘要/英文/H股/更正/问询函
        if any(k in title for k in ["摘要", "英文", "H股", "更正", "问询", "取消", "修订稿"]):
            continue
        if "年度报告" not in title and "半年度报告" not in title:
            continue
        url = STATIC + a["adjunctUrl"]
        return title, url, a.get("announcementTime")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--half", action="store_true", help="下半年报而不是年报")
    args = ap.parse_args()

    manifest = {}
    mpath = os.path.join(OUT, "manifest.json")
    if os.path.exists(mpath):
        manifest = json.load(open(mpath, encoding="utf-8"))

    for code, name, column, org in BANKS[:args.limit]:
        kind = "半年报" if args.half else "年报"
        fname = f"{code}_{name}_{args.year}{kind}.pdf"
        fpath = os.path.join(OUT, fname)
        if os.path.exists(fpath) and os.path.getsize(fpath) > 100_000:
            print(f"[skip] {name} 已存在")
            manifest[fname] = manifest.get(fname, {"code": code, "name": name, "local": fname})
            continue
        print(f"[query] {name} {args.year}{kind} ...", flush=True)
        try:
            res = query_report(code, name, column, org, args.year, args.half)
            if not res:
                print(f"  [miss] 没找到 {name} 的{kind}")
                continue
            title, url, tm = res
            r = requests.get(url, timeout=120, headers=HEADERS)
            r.raise_for_status()
            with open(fpath, "wb") as f:
                f.write(r.content)
            manifest[fname] = {
                "code": code, "name": name, "title": title, "url": url,
                "announcementTime": tm, "local": fname, "bytes": len(r.content),
            }
            print(f"  [ok] {title}  {len(r.content)//1024} KB")
        except Exception as e:
            print(f"  [fail] {type(e).__name__}: {e}")
        time.sleep(0.5)
        json.dump(manifest, open(mpath, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    json.dump(manifest, open(mpath, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    got = sum(1 for v in manifest.values() if v.get("bytes"))
    print(f"\n完成：manifest 共 {len(manifest)} 条，其中已下载 {got} 份")


if __name__ == "__main__":
    main()
