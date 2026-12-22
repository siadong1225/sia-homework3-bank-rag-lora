# 方向 B · 怎么自己跑 Colab（手把手）

只需一个 Google 账号 + 能打开 Colab 的网络，全程不用装任何本地软件，约 15–25 分钟。

## 第 0 步 · 打开笔记本（二选一）

**方式一（最省事，推荐）**：直接点这个一键打开链接，Colab 会自动从本作业 GitHub 仓库加载笔记本：

```
https://colab.research.google.com/github/siadong1225/sia-homework3-bank-rag-lora/blob/main/b/notebooks/hw3_lora_colab.ipynb
```

**方式二（手动上传）**：
1. 打开 https://colab.research.google.com ，Google 账号登录
2. 菜单「文件 → 上传笔记本」→ 选本地文件 `homework3/b/notebooks/hw3_lora_colab.ipynb`

## 第 1 步 · 选免费 GPU（关键，别漏）

菜单「运行时 → 更改运行时类型」→ 硬件加速器选 **T4 GPU** → 保存。

（不选 GPU 的话 Step 1 会直接断言报错提醒你，回去选即可。）

## 第 2 步 · 一键运行全部

菜单「运行时 → 全部运行」，弹窗点「仍然运行」。之后不用管，等它跑完。

各单元在干什么、大概多久：

| 单元 | 做什么 | 耗时 |
|---|---|---|
| Step 0 | 挂载 Google Drive（可选，失败不影响） | 几秒 |
| Step 1 | 装 unsloth、打印 GPU 名称 | 2–5 分钟 |
| Step 2 | 从 GitHub raw 拉训练/评测数据，显示条数 | 几秒 |
| Step 3 | 加载 Qwen3-1.7B 4bit + 挂 LoRA | 2–4 分钟（首次下模型 ~1.5GB） |
| Step 3b | **训练前基线**四格评测（原始模型） | 2–4 分钟 |
| Step 4 | 手写 PyTorch LoRA SFT，120 步，打印 loss 下降 | 3–6 分钟 |
| Step 5 | **训练后**四格评测，输出训练前 vs 训练后对照表 | 2–4 分钟 |
| Step 6 | 打印方向 A / B 能与界对照表 | 瞬间 |

跑完标志：最后两步分别打印出**四格对照表**和**方向 A/B 对比表**，且没有红色报错。

## 第 3 步 · 保存结果交作业

- 把 Step 5 的「四格对照（训练前 vs 训练后）」输出截图；
- 菜单「文件 → 下载 → 下载 .ipynb」，把带输出的笔记本一起交；
- 或「文件 → 保存到 Drive」留档。

## 常见报错与解法

1. **Step 2 显示「raw 下载失败」**：Colab 访问 GitHub raw 不通。解法：把仓库里 `b/data/` 下这 3 个文件手动上传到 Colab 左侧文件栏的 `/content/data/`：`train_sft.jsonl`、`eval_fourgrid.jsonl`、`fourgrid_meta.json`，然后重跑 Step 2 及之后。（这 3 个文件也在本地 `homework3/b/data/`。）
2. **Step 1 装 unsloth 报依赖冲突 / 提示重启运行时**：按提示点「重启运行时」，再「运行时 → 全部运行」一次即可。
3. **OOM / 显存不足**：确认选的是 T4 GPU（16GB），不是 CPU；重跑前「运行时 → 断开并删除运行时」释放显存。
4. **训练 loss 是 nan**：极少见，重跑 Step 4 一次（随机种子固定 42，可复现）。
5. **Session 超时断开**：Colab 免费版连续跑约 90 分钟会断，本笔记本 15–25 分钟能跑完，一般够；若断了大不了重跑，数据都在 GitHub 上不会丢。

## 为什么不用你在本机跑

方向 B 要 4bit 量化的 2B 模型做 SFT，本机没有 N 卡、也不必装一整套 torch/CUDA 环境；Colab 免费 T4 是专门干这个的，点几下就跑完，正好符合作业「Colab 免费 T4 跑 LoRA」的要求。
