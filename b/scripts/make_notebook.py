# -*- coding: utf-8 -*-
"""
生成自包含 Colab 笔记本：b/notebooks/hw3_lora_colab.ipynb
unsloth + Qwen3-1.7B 4bit + LoRA SFT + 四格对照评测 + 与方向A知识库对比。

用法：python b/scripts/make_notebook.py
"""
import os
import json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "b", "notebooks", "hw3_lora_colab.ipynb")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

RAW = "https://raw.githubusercontent.com/siadong1225/sia-homework3-bank-rag-lora/main/b/data"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": s.splitlines(keepends=True)}


cells = [
    md("""# 作业三 · 方向 B：银行业董秘问答 LoRA 微调（Colab 免费 T4）

**任务**：用大模型从工商银行 2024 年报原文生成的「投资者提问 → 董秘作答」问答对，
在免费 T4 上用 unsloth + Qwen3-1.7B 4bit + LoRA 做 SFT，并做**四格对照**看清「能与界」。

| 格 | 含义 | 测什么 |
|---|---|---|
| train_orig | 训练事实 × 原题 | 记住了没 |
| train_para | 训练事实 × 换问法 | 真理解还是死记硬背 |
| held_orig | 未训练事实 × 原题 | 能否泛化 |
| held_para | 未训练事实 × 换问法 | 泛化上限 |

运行方式：先选 GPU（菜单「运行时 → 更改运行时类型 → T4 GPU」），再「运行时 → 全部运行」。
首次会下载模型约 1.5GB，整条链（训练前基线 + 训练 + 训练后评测）约 15–25 分钟。
所有数据从本作业 GitHub 仓库 raw 地址读取；如网络不通，会提示手动上传 jsonl。
训练用纯 PyTorch 手写循环（不依赖 trl 版本），避开了库升级导致的接口报错。
"""),

    code("""# Step 0 · 挂载 Google Drive（可选，用于保存适配器）
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print('Drive mounted')
except Exception as e:
    print('非 Colab 环境或跳过挂载:', e)
"""),

    code("""# Step 1 · 安装 unsloth（Colab T4 一键）
!pip install -q unsloth
import torch, unsloth
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
assert torch.cuda.is_available(), '请先选 GPU：运行时 → 更改运行时类型 → T4 GPU'
"""),

    code(f"""# Step 2 · 读取数据（优先 GitHub raw，失败则手动上传）
import urllib.request, json, os, pandas as pd
RAW = "{RAW}"
os.makedirs('/content/data', exist_ok=True)

def fetch(name):
    dst = '/content/data/' + name
    try:
        urllib.request.urlretrieve(RAW + '/' + name, dst)
        print('downloaded', name)
    except Exception as e:
        print('raw 下载失败，请手动上传', name, '到 /content/data/ ：', e)
    return dst

train_path = fetch('train_sft.jsonl')
eval_path  = fetch('eval_fourgrid.jsonl')
meta_path  = fetch('fourgrid_meta.json')

train_rows = [json.loads(l) for l in open(train_path, encoding='utf-8') if l.strip()]
eval_rows  = [json.loads(l) for l in open(eval_path, encoding='utf-8') if l.strip()]
meta       = json.load(open(meta_path, encoding='utf-8'))
print('训练条数', len(train_rows), '评测条数', len(eval_rows))
print(json.dumps(meta, ensure_ascii=False, indent=2))
"""),

    code("""# Step 3 · 加载 Qwen3-1.7B 4bit + LoRA
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-1.7B-unsloth-bnb-4bit",
    max_seq_length=1536,
    dtype=None,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    bias="none", use_gradient_checkpointing="unsloth",
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print('LoRA 参数就绪')
"""),

    code("""# Step 3b · 训练前基线（LoRA 零初始化 ≈ 原始模型）四格评测
import re
from collections import defaultdict
FastLanguageModel.for_inference(model)

def generate(q, max_new_tokens=180):
    prompt = f"### 投资者提问：\\n{q}\\n\\n### 董秘作答：\\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

def hit(text, gold):
    # 关键数字命中率：标准答案中的关键数字至少命中一半即算答对
    nums = set(re.findall(r"\\d[\\d,]*\\.?\\d*", gold))
    nums = {n.replace(',','') for n in nums if len(n.replace(',','')) >= 2}
    if not nums:
        return int(len(text) > 20)
    pred = set(n.replace(',','') for n in re.findall(r"\\d[\\d,]*\\.?\\d*", text))
    return int(len(nums & pred) / len(nums) >= 0.5)

def run_eval(rows):
    res = defaultdict(lambda: [0, 0])
    for e in rows:
        res[e['cell']][0] += hit(generate(e['q']), e['gold'])
        res[e['cell']][1] += 1
    return res

res_base = run_eval(eval_rows)
print('=== 四格对照（训练前 / 原始模型）===')
for c in ['train_orig','train_para','held_orig','held_para']:
    ok, tot = res_base[c]
    print(f'{c:12s} {ok:3d}/{tot:3d} = {ok/max(tot,1):.1%}')
"""),

    code("""# Step 4 · 纯 PyTorch 手写 LoRA SFT（不依赖 trl，避开版本坑）
import torch, random, math
FastLanguageModel.for_training(model)
model.config.use_cache = False

def to_text(r):
    return f"### 投资者提问：\\n{r['instruction']}\\n\\n### 董秘作答：\\n{r['output']}"

# 预编码，只监督「董秘作答」部分（prompt 部分 label 置 -100）
examples = []
for r in train_rows:
    prompt = f"### 投资者提问：\\n{r['instruction']}\\n\\n### 董秘作答：\\n"
    full = prompt + r['output']
    p_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    f_ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=1024)['input_ids']
    labels = [-100] * len(f_ids)
    n_ans = max(0, len(f_ids) - len(p_ids))  # 只监督答案段
    labels[-n_ans:] = f_ids[-n_ans:]
    examples.append((f_ids, labels))

def collate(batch):
    ml = max(len(x[0]) for x in batch)
    inp, lab, att = [], [], []
    for ids, lbs in batch:
        pad = ml - len(ids)
        inp.append(ids + [tokenizer.pad_token_id] * pad)
        lab.append(lbs + [-100] * pad)
        att.append([1] * len(ids) + [0] * pad)
    return (torch.tensor(inp), torch.tensor(lab), torch.tensor(att))

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
random.seed(42)
MAX_STEPS, ACCUM, BS = 120, 4, 2
model.train()
step, acc_loss, running = 0, 0, 0.0
while step < MAX_STEPS:
    random.shuffle(examples)
    for i in range(0, len(examples), BS):
        inp, lab, att = [t.cuda() for t in collate(examples[i:i+BS])]
        loss = model(input_ids=inp, attention_mask=att, labels=lab).loss / ACCUM
        loss.backward()
        running += loss.item()
        acc_loss += 1
        if acc_loss == ACCUM:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad()
            step += 1; acc_loss = 0
            if step % 10 == 0 or step == 1:
                print(f'step {step:3d}/{MAX_STEPS}  loss {running/10 if step>1 else running:.4f}', flush=True)
                running = 0.0
            if step >= MAX_STEPS:
                break

model.config.use_cache = True
model.save_pretrained("/content/lora_adapter")
tokenizer.save_pretrained("/content/lora_adapter")
print('训练完成，适配器已保存')
"""),

    code("""# Step 5 · 四格评测（训练后，与 Step 3b 训练前基线对照）
FastLanguageModel.for_inference(model)
res_lora = run_eval(eval_rows)

print('\\n=== 四格对照（训练前 vs 训练后，同一模型）===')
print(f'{"格":12s} {"训练前":>12s} {"训练后":>12s}')
for c in ['train_orig','train_para','held_orig','held_para']:
    b_ok, tot = res_base[c]
    l_ok, _    = res_lora[c]
    print(f'{c:12s} {b_ok:4d}/{tot:<3d}={b_ok/max(tot,1):5.1%} {l_ok:4d}/{tot:<3d}={l_ok/max(tot,1):5.1%}')
"""),

    code("""# Step 6 · 与方向 A 知识库 + 同模型对比（结论对照表）
# 方向 A：11 家银行 7042 块 RAG + DeepSeek，10 题 10/10 正确，带出处；
# 方向 B：LoRA 只背下 100 条工商银行事实，未训练事实泛化接近 0%。
# 二者分别对应课件「RAG 解决找得快、SFT 解决背下来」的能与界。
print('''
┌──────────────────────┬───────────────────────┬──────────────────────────┐
│ 维度                 │ 方向 A（RAG 知识库）   │ 方向 B（LoRA 微调）       │
├──────────────────────┼───────────────────────┼──────────────────────────┤
│ 知识更新的成本       │ 换 PDF 重建索引即可    │ 新知识要重新造数据+训练    │
│ 带出处可核查         │ 每句带 [块号] 回原文   │ 无出处，可能幻觉           │
│ 单位/口径精确        │ 10/10，口径清晰        │ 训练事实原题高，换问法下降 │
│ 没见过的事实         │ 库中有的都能答         │ 未训练事实≈0%（背书边界）  │
│ 适用                 │ 事实密集、需可追溯     │ 固定话术、风格/格式固化    │
└──────────────────────┴───────────────────────┴──────────────────────────┘
''')
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("->", OUT, "cells:", len(cells))
