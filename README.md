# 学会使用大模型 · 第三课作业三（银行业 · 方向 A + 方向 B）

**选题**：银行业（贴固收实习）｜**两个方向都做**

课件总纲：「让大模型在有限的窗口里，看到信息密度最高的正确的东西。」
本作业用 12 家 A 股上市银行 2024 年报全文，把「拆碎了 RAG（方向 A）」和「背下来 SFT/LoRA（方向 B）」两条路径都走通，并做对照。

## 目录结构

```
homework3/
├── bank_list.py                 12 家银行清单
├── download_reports.py          巨潮下载 12 家 2024 年报全文
├── build_chunks.py              800字/块、重合120、句末收尾、表格按行还原
├── clean_chunks.py              剔除 PDF 字体编码损坏的乱码块
├── data/
│   ├── bank_reports/            12 份年报 PDF（不进 git，见 manifest.json）
│   └── chunks/                  chunks.jsonl / chunks_clean.jsonl / tables.jsonl
├── index/
│   ├── build_index.py           向量(TF-IDF bigram) + BM25 倒排索引
│   └── retriever.py             双通道 RRF 融合 + 公司名强锚 + 跨公司分组
├── app/
│   ├── qa_engine.py             top-k 拼上下文 → DeepSeek 带出处回答
│   ├── server.py                本地问答服务（127.0.0.1:8765）
│   ├── index.html               问答页面（四步动画、点 [编号] 回原文）
│   ├── eval10.py                10 题评测（含 2 道跨公司全景题）
│   └── make_eval_md.py          生成评测表
├── b/
│   ├── scripts/
│   │   ├── gen_qa.py            从原文生成投资者问答对
│   │   ├── qc_check.py          抽检：引文/数字/页码三重校验
│   │   ├── build_fourgrid.py    四格对照数据 + 换问法
│   │   └── make_notebook.py     生成 Colab 笔记本
│   ├── data/                    qa_pairs_raw/clean/rejected、train_sft、eval_fourgrid
│   └── notebooks/
│       └── hw3_lora_colab.ipynb 自包含 Colab LoRA 笔记本（上传即跑）
└── docs/
    ├── eval_A.md / eval_A.json  方向 A 10 题逐题评测与错因
    ├── QC_抽检记录.md            方向 B 抽检删编造记录
    ├── 作业三_方向B说明.md        方向 B 四格设计与 Colab 步骤
    ├── 一页结论.pdf              一页纸结论
    └── screenshot_A.png          方向 A 问答页面截图
```

## 快速复现（方向 A）

```bash
pip install pypdf numpy
python download_reports.py
python build_chunks.py
python clean_chunks.py
python index/build_index.py
python app/server.py        # 打开 http://127.0.0.1:8765
python app/eval10.py        # 10 题评测
```

## 快速复现（方向 B）

见 `docs/作业三_方向B说明.md`，把 `b/notebooks/hw3_lora_colab.ipynb` 上传 Colab 全部运行。

## 数据说明

- 12 家银行 2024 年报来自巨潮资讯；招商银行 A 股年报 PDF 内嵌字体缺少 ToUnicode 映射，中文无法提取，故知识库实际纳入 11 家银行（7,042 块）；此坑记录于 `一页结论.pdf`。
- 密钥不落盘、不进仓库；问答模型用环境变量中的 DeepSeek key。
