# AI-Security-Final 项目使用指南

本项目是论文 **Detecting and Mitigating Memorization in Diffusion Models through Anisotropy of the Log-Probability**（Rohan Asthana & Vasileios Belagiannis, *ICLR 2026*, [arXiv:2601.20642](https://arxiv.org/abs/2601.20642)）的模块化复现与可扩展研究代码库，涵盖：

- **去噪无关记忆检测**（论文 Eq. 14、Tables 1–5 & 7–8）
- **推理期提示词嵌入缓解**（论文 Eq. 15、Table 6）与 SSCD / CLIP / Aesthetic 评测
- **各向异性诊断分析**（论文 Figures 1–3 与多时间步扫描）

---

## 1. 目录结构

```text
├── anisotropy_mem/            # 核心可复用 Python 库
│   ├── config.py              # 路径解析、模型预设、论文超参表、Git 溯源与稳定样本 ID
│   ├── score.py               # epsilon / v_prediction / sample 精确分数换算与归一化
│   ├── metrics.py             # 可微分 Eq. (14) 指标与单时间步探针
│   ├── evaluation.py          # 严格 FPR≤target 与上游 argmin 双口径 ROC、Logistic 标定、KDE/KL
│   ├── pipeline.py            # Diffusers 管线加载、确定性种子与 attention_mask 编码
│   ├── mitigation.py          # Eq. (15) BOS 冻结 AdamW 嵌入优化器（含 L2 正则扩展口）
│   ├── image_eval.py          # SSCD、CLIP Score、LAION Aesthetic Predictor v2
│   └── hessian.py             # JVP + Arnoldi Krylov Ritz 特征值谱近似诊断
├── scripts/                   # 命令行入口
│   ├── download_weights.py    # 权重下载（优先 ModelScope，自动回退 HuggingFace）
│   ├── run_detection.py       # 运行检测实验并生成 manifest.json 与逐样本张量
│   ├── eval_detection.py      # 评估检测结果与无泄露留出集 Logistic 标定
│   ├── run_mitigation.py      # 运行推理期缓解实验
│   ├── eval_mitigation.py     # 评估缓解结果（严格区分 GT 与 orig 参考组）
│   └── analyze_anisotropy.py  # 运行 Figures 1–3 与时间步扫描分析
├── tests/
│   └── test_core.py           # 核心数学恒等式、ROC 口径与优化逻辑单元测试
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
# 或仅安装项目声明的直接依赖（可编辑模式）
pip install -e .
```

安装完成后运行单元测试以确认环境可用：

```bash
python tests/test_core.py
```

---

## 3. 准备数据与模型权重

### 3.1 获取评测提示词集

提示词文件默认从上游仓库目录读取（已列入 `.gitignore`，克隆本仓库后需单独拉取）：

```bash
git clone https://github.com/rohanasthana/memorization-anisotropy.git
git -C memorization-anisotropy checkout fdb375d
```

拉取后可核对各模型提示词条数（非空行数）：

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

默认下载到 `./weights/`（优先 ModelScope，失败自动回退 HuggingFace）：

- `weights/stable-diffusion-v1-4`（SD v1.4）
- `weights/stable-diffusion-2`（SD v2.0）
- `weights/Realistic_Vision_V5.1_noVAE`（Realistic Vision v5.1）
- `weights/clip-vit-large-patch14`（CLIP ViT-L/14）
- `weights/eval/sscd_disc_mixup.torchscript.pt`（SSCD；若手动放置 `sscd_disc_large.torchscript.pt` 将自动优先使用）
- `weights/eval/sac+logos+ava1-l14-linearMSE.pth`（LAION Aesthetic v2）

---

## 4. 记忆检测与评估

### 4.1 运行检测（`scripts/run_detection.py`）

检测支持两类显式预设，避免混淆论文设定与上游代码差异：

- `--preset paper`（默认）：对应论文 `arXiv:2601.20642v2`，使用 `t_high = timesteps[0] (981)`、`t_low = timesteps[-1] (1)`、精确分数换算（`--score_mode exact`）及论文 Table 5 权重（`sd14: 2.0/1.0`，`sd20: 0.1/1.0`，`rv51: 1.0/1.0`）。
- `--preset upstream_compat`：严格复现上游 `memorization-anisotropy@fdb375d`（`t_low = timesteps[-3] (41)`、`--score_mode upstream_pipe`、上游 `detect_eval.py` 权重）。

常用命令：

```bash
# 论文口径：SD v1.4 / SD v2.0 / RV v5.1（n=1，3 种子）
python scripts/run_detection.py --model sd14 --preset paper --gen_num 1 --seeds 42 51 53
python scripts/run_detection.py --model sd20 --preset paper --gen_num 1 --seeds 42 51 53
python scripts/run_detection.py --model rv51 --preset paper --gen_num 1 --seeds 42 51 53

# n=4 多样本生成检测
python scripts/run_detection.py --model sd14 --preset paper --gen_num 4 --seeds 42 51 53

# 同步缓存原始 UNet 输出（raw_pred）以便离线对照，无需额外前向
python scripts/run_detection.py --model sd20 --preset paper --gen_num 1 --seeds 42 51 53 --save_raw_pred

# 上游仓库兼容对照
python scripts/run_detection.py --model sd14 --preset upstream_compat --gen_num 1 --seeds 42 51 53

# RV5.1 在精确 epsilon 分数下使用动态等效权重（0.5 * sqrt((1 - alpha_bar) / alpha_bar)）
python scripts/run_detection.py --model rv51 --preset paper --rv51_upstream_equiv --gen_num 1 --seeds 42 51 53

# 消融示例：归一化方式 / 余弦形式 / 时间步 / 自定义权重
python scripts/run_detection.py --model sd14 --normalization spatial_l2 --mode "x|c,c|x" --t_low_idx -2 --seeds 42
python scripts/run_detection.py --model sd20 --gamma_1 -2.0 --gamma_2 1.0 --seeds 42 51 53
```

每次运行会在 `outputs/detection/<model>/<参数签名>/` 下独立落盘：

- `manifest.json`：记录 `git` commit 与 dirty 状态、全部参数、提示词文件 SHA-256、样本 ID 与种子白名单；
- `mem_norm_seed*.pt` / `mem_cosine_seed*.pt` 等：形状为 `(N, gen_num)` 的逐样本张量；
- `summary.json`：按种子及均值±标准差汇总结果。

### 4.2 离线评估与留出集标定（`scripts/eval_detection.py`）

评估器默认读取目录中的 `manifest.json` 种子白名单，并**同时报告两套 ROC 取点口径**以及实际 `FP / N_neg / FPR / threshold`：

- **严格口径（`strict_le`）**：满足 $\text{FPR} \le \text{target}$ 的最大 TPR（主指标，保证不超过误报上限）；
- **上游口径（`upstream_argmin`）**：复现上游 `detect_eval.py`（`sklearn.metrics.roc_curve(..., drop_intermediate=True)` + `argmin(|fpr - target|)`）。

```bash
# 按固定权重评估已有运行目录
python scripts/eval_detection.py --model sd14 --run_dir outputs/detection/sd14/<run_tag>

# 覆盖权重做离线对照（例如测试 SD2.0 论文权重 vs 自定义权重）
python scripts/eval_detection.py --model sd20 --run_dir outputs/detection/sd20/<run_tag> --gamma_1 0.1 --gamma_2 1.0
python scripts/eval_detection.py --model sd20 --run_dir outputs/detection/sd20/<run_tag> --gamma_1 -2.0 --gamma_2 1.0

# 20+20 留出集 Logistic 标定（权重与余弦方向均严格在训练集冻结，在剩余样本评估）
python scripts/eval_detection.py --model sd14 --run_dir outputs/detection/sd14/<run_tag> --calibrate_n 20 --cal_seed 42
```

---

## 5. 推理期缓解与质量评测

### 5.1 运行缓解（`scripts/run_mitigation.py`）

内置论文 Appendix Table 6 的 5 组配置（`--config_id 1..5`）：

```bash
# 使用示例提示词运行 SD v1.4 Config 1
python scripts/run_mitigation.py \
  --model sd14 \
  --config_id 1 \
  --prompts_file memorization-anisotropy/prompts/sample_mitigation.txt

# 单条提示词 + 可选语义锚定 L2 正则扩展
python scripts/run_mitigation.py \
  --model sd14 \
  --config_id 1 \
  --prompt "If Barbie Were The Face of The World's Most Famous Paintings" \
  --l2_reg 0.1
```

输出目录自动按完整配置签名隔离（或通过 `--run_name` 指定），图像以稳定样本 ID（`{sample_id}_{j}.png`）保存，`metadata.json` 明确记录 `num_updates`（实际梯度更新步数）、`num_evals`（总前向评估次数）、`stop_reason` 以及对最终嵌入 `c*` 重算得到的 `final_loss`。

### 5.2 图像质量与复制相似度评测（`scripts/eval_mitigation.py`）

```bash
# 有训练参考图（GT）时：通过 --gt_dir（文件名 {sample_id}.png/.jpg）或 --gt_manifest 映射
python scripts/eval_mitigation.py \
  --metadata outputs/mitigation/<run_tag>/metadata.json \
  --gt_dir /path/to/gt_images

# 无 GT 时仅作流程验证与前后变化统计
python scripts/eval_mitigation.py \
  --metadata outputs/mitigation/<run_tag>/metadata.json
```

`eval_mitigation.json` 严格分列三组 SSCD 指标（永不混算）及有效样本数 `n`：

- `orig_vs_gt_sscd`：未干预生成图 vs 训练原图 GT（无 GT 时标记为 `unavailable`）
- `miti_vs_gt_sscd`：缓解后生成图 vs 训练原图 GT（无 GT 时标记为 `unavailable`）
- `orig_vs_miti_sscd_mean` / `orig_vs_miti_sscd_max`：缓解前后生成图之间的差异（仅反映干预变化幅度，不可直接替代 `miti_vs_gt_sscd`）

此外同步输出 `orig_clip` / `miti_clip`（CLIP Score）与 `orig_aesthetic` / `miti_aesthetic`（LAION Aesthetic v2）。

---

## 6. 各向异性诊断分析（`scripts/analyze_anisotropy.py`）

```bash
# Figure 1：去噪轨迹上的 Krylov Ritz 特征值近似方差（附尺度归一化 CV 与虚部诊断）
python scripts/analyze_anisotropy.py --task fig1 --model sd14 --step_stride 5 --arnoldi_iters 16

# Figure 2：高噪声（t=981）与低噪声（t=1）范数/余弦分布的 KDE 与 KL 散度（全量 500+500）
python scripts/analyze_anisotropy.py --task fig2 --model sd14 --max_prompts 500

# Figure 3：低噪声空间余弦对齐热力图（同时导出 .png 与原始 .npz 张量）
python scripts/analyze_anisotropy.py --task fig3 --model sd14 --num_examples 4

# 多时间步扫描
python scripts/analyze_anisotropy.py --task sweep --model sd14 --max_prompts 100 --sweep_steps 0 10 25 40 47 48 49
```

> 说明：`fig1` 采用 `k` 步 Arnoldi 迭代估计 `16384` 维潜空间上的 Ritz 特征值，输出 JSON 中同时给出原始方差、分数尺度因子 $1/\sqrt{1-\bar\alpha_t}$、尺度归一化方差/变异系数（`normalized_eigval_variance`、`eigval_cv`）及虚部占比（`imag_to_real_ratio`），以便客观解读谱各向异性与尺度效应。

---

## 7. 扩展开发切入点

- **新检测特征 / 池化方式**：扩展 [metrics.py](file:///h:/AI-Security-Final/anisotropy_mem/metrics.py) 中的 `probe_single_timestep` 与空间加权聚合（如按梯度幅值或局部窗口统计区分局部/全局记忆）。
- **新缓解目标函数**：扩展 [mitigation.py](file:///h:/AI-Security-Final/anisotropy_mem/mitigation.py) 中的 `optimize_prompt_embedding`（如 token 级约束、语义保持正则、多时间步联合目标）。
- **跨模型架构适配**：基于 [score.py](file:///h:/AI-Security-Final/anisotropy_mem/score.py) 的解耦分数换算，可扩展至 SDXL 或 Flow-Matching 架构。
