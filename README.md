# AI-Security-Final 项目使用指南

本项目是论文 **Detecting and Mitigating Memorization in Diffusion Models through Anisotropy of the Log-Probability**（Rohan Asthana & Vasileios Belagiannis, *ICLR 2026*, [arXiv:2601.20642](https://arxiv.org/abs/2601.20642)）的模块化复现与可扩展研究代码库，涵盖：

- **去噪无关记忆检测与完整预测缓存**（论文 Eq. 14、Tables 1–5 & 7–8，支持离线零模型回放）
- **推理期提示词嵌入缓解与严格配对评测**（论文 Eq. 15、Table 6，SSCD / CLIP / Aesthetic v2）
- **各向异性诊断分析**（论文 Figures 1–3 与多时间步扫描）

---

## 1. 目录结构

```text
├── anisotropy_mem/            # 核心可复用 Python 库
│   ├── config.py              # 路径解析、模型预设、论文超参表、Git 溯源与稳定样本 ID
│   ├── io_utils.py            # 原子读写、严格 RFC-8259 JSON、SHA-256 与防覆盖目录分配
│   ├── score.py               # epsilon / v_prediction / sample 精确分数换算与归一化
│   ├── metrics.py             # 可微分 Eq. (14) 指标与在线/离线共用纯张量计算
│   ├── evaluation.py          # 严格 FPR≤target 与上游 argmin 双口径 ROC、Logistic 标定、KDE/KL
│   ├── pipeline.py            # Diffusers 管线加载、确定性种子与 attention_mask 编码
│   ├── mitigation.py          # Eq. (15) BOS 冻结 AdamW 嵌入优化器（含 L2 正则扩展口）
│   ├── mitigation_eval.py     # 严格按 (sample_id, seed, generation_index) 配对的缓解评测引擎
│   ├── image_eval.py          # SSCD（含 1-to-1 直接配对）、CLIP Score、LAION Aesthetic v2
│   └── hessian.py             # JVP + Arnoldi Krylov Ritz 特征值谱近似诊断
├── scripts/                   # 命令行入口
│   ├── download_weights.py    # 权重下载（优先 ModelScope，自动回退 HuggingFace）
│   ├── run_detection.py       # 检测基准运行（可选 --save_raw_pred / --save_unet_outputs 分片缓存）
│   ├── eval_detection.py      # 离线复评（严格继承 manifest 参数并独立落盘 evaluations/）
│   ├── replay_detection.py    # 纯 CPU 零模型离线回放 F1 预测分片并校验在线一致性
│   ├── run_mitigation.py      # 推理期缓解生成（记录显式 generation_index 与相对路径）
│   ├── eval_mitigation.py     # 严格配对缓解评测（独立落盘 evaluations/）
│   └── analyze_anisotropy.py  # Figures 1–3 与时间步扫描（NPZ 与 JSON 共享 run_id）
├── tests/
│   ├── test_core.py           # 核心数学恒等式、ROC 口径与优化逻辑单元测试
│   └── test_execution_p0_f1.py# P0-1/P0-2/P0-3/F1 全流程与反例回归测试
├── pyproject.toml             # 包元信息与直接依赖声明
├── requirements.txt           # 实测环境 pip 锁定依赖
└── environment.yml            # 实测 Conda 环境导出（不含本机 prefix）
```

---

## 2. 环境配置

### 方式 A：使用 Conda（推荐）

```bash
conda env create -f environment.yml
conda activate diffusion-sampler
```

### 方式 B：使用 pip 安装

```bash
pip install -r requirements.txt
# 或安装项目声明的直接依赖（可编辑模式）
pip install -e .
```

运行全部回归测试确认环境与逻辑无误：

```bash
python -B tests/test_core.py
python -B tests/test_execution_p0_f1.py
```

---

## 3. 准备数据与模型权重

### 3.1 获取评测提示词集

提示词文件默认从上游仓库目录读取（已列入 `.gitignore`，克隆本仓库后需单独拉取）：

```bash
git clone https://github.com/rohanasthana/memorization-anisotropy.git
git -C memorization-anisotropy checkout fdb375d
```

各模型默认提示词条数（非空行数）：

| 模型 | 记忆提示词文件 | 条数 | 非记忆提示词文件 | 条数 |
| --- | --- | ---: | --- | ---: |
| `sd14` | `memorization-anisotropy/prompts/sd1_mem.txt` | 500 | `memorization-anisotropy/prompts/sd1_nmem.txt` | 500 |
| `sd20` | `memorization-anisotropy/prompts/sd2_mem.txt` | 219 | `memorization-anisotropy/prompts/sd2_nmem.txt` | 500 |
| `rv51` | `memorization-anisotropy/prompts/RV_mem.txt` | 90 | `memorization-anisotropy/prompts/RV_nmem.txt` | 90 |

如需自定义路径，可通过环境变量覆盖：

```bash
export PROMPTS_DIR=/path/to/prompts
export WEIGHTS_DIR=/path/to/weights
export OUTPUT_DIR=/path/to/outputs
```

### 3.2 下载模型与评测权重

```bash
python scripts/download_weights.py
# 或按需指定子集：
python scripts/download_weights.py --models sd14 sd20 rv51 clip_l14 eval
```

---

## 4. 记忆检测、离线复评与 F1 预测缓存回放

### 4.1 两个缓存开关的区别（重要）

| 参数 | 默认值 | 保存内容 | 适用场景 |
| --- | --- | --- | --- |
| `--save_raw_pred` | 关闭 | 从原始 UNet 输出直接算出的标量张量 `*_raw_norm_seed*.pt` / `*_raw_cosine_seed*.pt`（形状 `[N, n]`） | 离线快速对比 raw 标量与 exact score 标量 |
| `--save_unet_outputs` | 关闭 | 高/低两时间点的四份完整原始 UNet 输出（`uncond_high`, `cond_high`, `uncond_low`, `cond_low`，保留原始 dtype 如 `bfloat16`）与实际输入 `x_T`，按 `--shard_size`（默认 32 条/片）写入 `predictions/seed<S>/{mem,nmem}/shard_00000.pt` | 纯 CPU 零模型离线回放、任意空间池化/局部 patch 分析、跨时间引导夹角与重算任意 score/norm/mode 消融 |

两个开关完全独立，可按需单独或同时启用；关闭时不产生额外搬运开销，也不会改变随机数或前向次数（每条 prompt 始终仅 2 次批量 UNet 前向）。

### 4.2 运行检测（`scripts/run_detection.py`）

每次运行写入独立内容哈希目录，并在全部文件校验完成后原子发布 `manifest.json`（`status="completed"`）并清除 `.incomplete` 标记：

```text
outputs/detection/<model>/<run_id>/
  manifest.json                  # 完整前向身份、参数、文件 SHA-256、样本 ID 与种子白名单
  summary.json                   # 在线汇总（严格 RFC-8259 JSON，+inf 阈值为 null + predict_none=true）
  mem_norm_seed42.pt ...         # [N, n] float32 标量张量
  predictions/seed42/            # 仅在 --save_unet_outputs 时生成
    mem/shard_00000.pt ...
    nmem/shard_00000.pt ...
  evaluations/<eval_id>/         # 每次离线复评 / 回放独立保存，永不覆盖旧报告
    result.json / replay.json
```

常用命令：

```bash
# 论文口径（t_high=981, t_low=1, score_mode=exact）
python scripts/run_detection.py --model sd14 --preset paper --gen_num 1 --seeds 42 51 53
python scripts/run_detection.py --model sd20 --preset paper --gen_num 1 --seeds 42 51 53
python scripts/run_detection.py --model rv51 --preset paper --gen_num 1 --seeds 42 51 53

# 开启完整两时间点原始预测缓存（F1）与原始标量缓存
python scripts/run_detection.py --model sd14 --preset paper --gen_num 1 --seeds 42 \
  --save_raw_pred --save_unet_outputs --shard_size 32

# 上游仓库兼容对照（fdb375d: t_low=41, score_mode=upstream_pipe）
python scripts/run_detection.py --model sd14 --preset upstream_compat --gen_num 1 --seeds 42 51 53

# RV5.1 动态等效权重（0.5 * sqrt((1 - alpha_bar) / alpha_bar)）
python scripts/run_detection.py --model rv51 --preset paper --rv51_upstream_equiv --gen_num 1 --seeds 42 51 53
```

### 4.3 离线复评（`scripts/eval_detection.py`）

当目录包含 `manifest.json` 时，**仅传 `--run_dir` 即可自动继承**运行时的 `model`、`preset`、`gen_num`、`gamma_1`、`gamma_2` 与种子列表，同时校验每个 `.pt` 的 SHA-256、形状、有限值与样本 ID：

```bash
# 仅传运行目录：精确复现在线各 seed 指标并写入独立 evaluations/<eval_id>/result.json
python scripts/eval_detection.py --run_dir outputs/detection/sd20/<run_id>

# 仅覆盖 gamma_1（gamma_2 仍自动继承 manifest），不覆盖原评估结果
python scripts/eval_detection.py --run_dir outputs/detection/sd20/<run_id> --gamma_1 -2.0

# 仅评估部分种子或 raw 标量特征
python scripts/eval_detection.py --run_dir outputs/detection/sd14/<run_id> --seeds 42 --use_raw_pred

# 20+20 留出集 Logistic 标定（拟合权重与余弦符号均严格在训练集冻结）
python scripts/eval_detection.py --run_dir outputs/detection/sd14/<run_id> --calibrate_n 20 --cal_seed 42
```

- 若显式传入与 manifest 冲突的不可变前向参数（如错误 `--model`、`--gen_num`、`--preset`），或目录存在 `.incomplete` / 损坏清单 / 篡改文件，程序会直接报错停止。
- 对无 `manifest.json` 的历史目录会标记 `legacy_mode=true` 并列出 `unverified_checks`；显式 `--out_json` 默认拒绝覆盖已有文件（需 `--allow_overwrite` 显式放行）。

### 4.4 纯 CPU 离线回放（`scripts/replay_detection.py`）

对启用 `--save_unet_outputs` 的目录，可在**不加载任何扩散模型权重、不调用 GPU/网络**的情况下从分片重算指标、校验与在线标量的一致性，并提取局部 patch 余弦与跨时间引导向量夹角：

```bash
# 继承 manifest 配置离线重算并校验与在线 .pt 误差
python scripts/replay_detection.py --run_dir outputs/detection/sd14/<run_id>

# 离线免推理切换归一化 / 融合权重 / score_mode / 对齐方式
python scripts/replay_detection.py --run_dir outputs/detection/sd20/<run_id> \
  --score_mode raw_pred --normalization spatial_l2 --gamma_1 -2.0
```

---

## 5. 推理期缓解与严格配对评测

### 5.1 运行缓解（`scripts/run_mitigation.py`）

```bash
python scripts/run_mitigation.py \
  --model sd14 \
  --config_id 1 \
  --prompts_file memorization-anisotropy/prompts/sample_mitigation.txt
```

- 每个样本记录稳定的 `(sample_id, seed, generation_index, relative_path)`；
- `metadata.json` 明确区分 `num_updates`（实际梯度更新次数）、`num_evals` 与 `stop_reason`，并对最终嵌入 `c*` 重算 `final_loss`。

### 5.2 严格配对评测（`scripts/eval_mitigation.py`）

```bash
# 有训练参考图 GT 时（按 {sample_id}.png/.jpg 或 --gt_manifest 配对）
python scripts/eval_mitigation.py \
  --metadata outputs/mitigation/<run_id>/metadata.json \
  --gt_dir /path/to/gt_images

# 无 GT 时（仅校验流程、CLIP/Aesthetic 前后变化及 orig-vs-miti 自变化幅度）
python scripts/eval_mitigation.py \
  --metadata outputs/mitigation/<run_id>/metadata.json
```

每次评测独立写入 `<run_dir>/evaluations/<eval_id>/eval_mitigation.json`，并保证：
- 原图与缓解图严格按 `(sample_id, seed, generation_index)` 配对（先保留编号再过滤缺图，绝不对过滤后的列表直接 zip）；
- 存在 GT 时，同一提示词的所有 GT 图为原图与缓解图共享，输出逐对差值 $D_j = O_j - M_j$（正值表示与训练参考图相似度下降）、提示词等权均值、生成样本均值与同分母 `>0.5` 比例；
- 无 GT、无 SSCD 权重或交集为 0 时，`paired_gt_effect.prompt_mean` 明确为 `null` 并给出 `status` 原因，绝不以 `orig` 替代 GT 或填 `0`；
- `orig_vs_miti_direct_sscd` 按同编号 1-to-1 直接计算，仅衡量缓解前后自变化程度。

---

## 6. 各向异性诊断分析（`scripts/analyze_anisotropy.py`）

```bash
# Figure 1：Krylov Ritz 特征值近似轨迹（按 prompt ID 与 seed 独立建目录）
python scripts/analyze_anisotropy.py --task fig1 --model sd14 --step_stride 5 --arnoldi_iters 16

# Figure 2：高/低噪声分布 KDE 与 KL（NPZ 与 summary.json 共享同一 run_id 目录）
python scripts/analyze_anisotropy.py --task fig2 --model sd14 --max_prompts 500

# Figure 3：低噪声空间余弦对齐热力图
python scripts/analyze_anisotropy.py --task fig3 --model sd14 --num_examples 4

# 多时间步扫描
python scripts/analyze_anisotropy.py --task sweep --model sd14 --max_prompts 100 --sweep_steps 0 10 25 40 47 48 49
```
