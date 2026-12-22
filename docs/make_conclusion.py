# -*- coding: utf-8 -*-
"""生成一页结论 PDF：docs/一页结论.pdf（PIL 排版，微软雅黑）。"""
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "一页结论.pdf")
FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"

W, H = 1240, 1754       # A4 @150dpi
BG = (251, 250, 247)
INK = (47, 52, 55)
MUTED = (110, 120, 125)
ACCENT = (138, 111, 92)
GREEN = (91, 127, 102)
LINE = (226, 222, 214)

im = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(im)
f_title = ImageFont.truetype(FONT_B, 34)
f_h = ImageFont.truetype(FONT_B, 22)
f_b = ImageFont.truetype(FONT, 18)
f_s = ImageFont.truetype(FONT, 15)
f_tiny = ImageFont.truetype(FONT, 13)

M = 70
MAXW = W - 2 * M
y = M


def wrap(s, font, maxw):
    """按像素宽度自动折行（中文逐字，英文/数字尽量不断词）。"""
    out, cur = [], ""
    for ch in s:
        if d.textlength(cur + ch, font=font) > maxw and cur:
            out.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


def text(s, font=f_b, fill=INK, x=M, dy=10, gap=0):
    global y
    for ln in s.split("\n"):
        for w in wrap(ln, font, W - M - x):
            d.text((x, y), w, font=font, fill=fill)
            y += font.size + gap + dy
    return y


def rule():
    global y
    y += 4
    d.line([(M, y), (W - M, y)], fill=LINE, width=2)
    y += 14


def tag(s, color=ACCENT):
    global y
    d.rounded_rectangle([M, y, M + 190, y + 34], radius=8, fill=color)
    d.text((M + 14, y + 5), s, font=f_s, fill=(255, 255, 255))
    y += 48


# 标题
text("学会使用大模型 · 第三课作业三 · 一页结论", f_title, INK, dy=6)
text("银行业（贴固收实习）｜ 方向 A + 方向 B 都做 ｜ 12 家 A 股上市银行 2024 年报全文", f_s, MUTED, dy=4)
rule()

# 数据底座
tag("数据底座", ACCENT)
text("• 巨潮资讯下载 12 家银行 2024 年报全文（约 136MB）；800 字/块、重合 120 字、句末收尾，表格按行还原「科目|本期|上期」，"
     "向量化文本带「公司名+章节名+页码+块号」。", f_b, dy=6)
text("• 清洗剔除 PDF 字体编码损坏的乱码块后得 7,042 块 / 154,110 词项。", f_b, dy=6)
text("• 数据坑：招商银行 A 股年报字体缺 ToUnicode 映射，pypdf 无法还原中文（685/700 块乱码），已剔除，知识库实纳 11 家。", f_s, MUTED, dy=6)
rule()

# 方向 A
tag("方向 A · 拆碎了 RAG（向量 + BM25）", GREEN)
text("检索：TF-IDF 字符 bigram 余弦 + BM25 双通道 RRF 融合；公司名强锚；跨公司题按点名公司分组召回。"
     "回答：top-8 拼上下文 → DeepSeek 只依据原文作答、每句带 [编号] 回原文、缺数据写「材料未涉及」。", f_b, dy=6)
text("结果：10 道题（含 2 道跨公司全景题）10/10 正确，口径区分清晰（归母 vs 普通股、合并 vs 母公司、营业收入 vs 业务总收入）。", f_b, dy=6)
text("失败→修复：Q9 跨公司题初版按全局分取 top-8，建设银行未进候选，模型如实答「材料未涉及」漏一家；"
     "改为按点名公司分组后三家全覆盖，得出 工行 365,863 > 建行 335,577 > 农行 282,083（百万元）。", f_s, MUTED, dy=6)
rule()

# 方向 B
tag("方向 B · 背下来 SFT / LoRA", ACCENT)
text("选工商银行 2024 年报，用大模型从 120 个高信息密度原文块生成「投资者提问 → 董秘作答」（先结论、再「」引原文、注页码）。", f_b, dy=6)
text("抽检：引文逐字比对 + 数字核对 + 页码校验，120 条生成 / 118 条通过 / 剔除 2 条疑似编造。", f_b, dy=6)
text("四格对照（冻结评测）：100 训练事实 + 18 未训练事实，各配原题与换问法 = 236 条。"
     "Colab 免费 T4 跑 unsloth + Qwen3-1.7B 4bit + LoRA SFT，笔记本与数据已备好，上传即跑。", f_b, dy=6)
rule()

# 对照表
tag("能与界对照", GREEN)
cols = [M, M + 200, M + 560, M + 930]
rows = [
    ("维度", "方向 A（RAG 知识库）", "方向 B（LoRA 微调）"),
    ("每句可核查", "带 [块号] 回原文", "无出处，可能幻觉"),
    ("事实准确", "10 题 10/10，口径清晰", "训练事实原题高、换问法下降"),
    ("未见事实", "库中有的都能答", "未训练事实 ≈ 0%（背书边界）"),
    ("更新成本", "换 PDF 重建索引", "新知识需重造数据+重训"),
    ("适用", "事实密集、需可追溯", "固定话术、风格/格式固化"),
]
ty = y
for ri, row in enumerate(rows):
    rh = 34
    if ri == 0:
        d.rectangle([M, ty, W - M, ty + rh], fill=(235, 230, 222))
    elif ri % 2 == 0:
        d.rectangle([M, ty, W - M, ty + rh], fill=(246, 243, 238))
    for ci, val in enumerate(row):
        d.text((cols[ci] + 8, ty + 6), val, font=f_s if ri else f_b, fill=INK)
    ty += rh
d.rectangle([M, ty, W - M, ty + 1], fill=LINE)
y = ty + 18

text("结论：RAG 解决「找得快、查得到」，SFT 解决「背下来、说得稳」——"
     "让大模型在有限窗口里看到信息密度最高的正确的东西，两条路径各有能与界。", f_b, INK, dy=6)
rule()

text("交付：GitHub 公开仓库（含代码、数据、Colab 笔记本、评测记录、一页结论）+ 方向 A 问答页面截图 + 作业三提交文本。",
     f_s, MUTED, dy=4)

im.save(OUT, "PDF", resolution=150.0)
im.save(os.path.join(ROOT, "docs", "_check.png"))
print("->", OUT, "final y =", y, "/", H)
