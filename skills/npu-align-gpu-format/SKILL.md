---
name: npu-align-gpu-format
description: >-
  NPU→GPU 对齐数据采集技能：按内网 GPU agent 的对齐要求清单产出可比数据
  （4 目录格式、指纹自检、逐次 kernel、15 字段 meta）。
  当用户说"重采对齐数据"/"按 GPU 口径采集"/"出新数据包给 GPU"，
  或需要验证 NPU 侧模型构型/工作量与 GPU 一致时使用。
  Use when producing GPU-comparable NPU benchmark data packages
  (4-dir format, fingerprint self-check, per-invocation kernel stats).
---

# npu-align-gpu-format：NPU→GPU 对齐数据采集

## 概述

解决的问题：NPU 与 GPU 两侧数据口径不一致导致倍数不可比（工作量缺口、dtype 漂移、
构型差异），来回返工。本 skill 固化"发数据包前必须过的硬检查"，以及产出
GPU 可直接分析的 4 目录格式。

沉淀自：2026-11 四模型（nanoGPT/llama16h/llama1_meta/llava）对齐项目。
LLaMA(小) eval batch 1 vs GPU 32 的缺口曾浪费一轮完整采集——本 skill 的核心
价值就是防这个。

## 硬检查清单（发数据包前逐项过，任何一项不过不发）

1. **n_params 精确命中** GPU 基准（不是 ±tolerance，是精确相等）
   ——构型差异的最快发现手段（层数/intermediate/vocab 任何一项错都会体现）
2. **batch/seq 逐组合对齐**：eval 与 train 分开口径（GPU 常有 batch_size_override）
3. **dtype 逐模型逐组合对齐**：同一模型 eval/train 可不同（如 llama16h eval fp16 / train fp32）
4. **输入内容一致性**：text-only 契约（如 LLaVA 不喂 pixel_values，与 GPU 一致）
5. **15 字段 meta 齐全**：模型构型 8 项 + 采集口径 4 项 + 栈版本 3 项

## 产出格式（GPU 4 目录格式）

```
<model>/
├── eager_eval/      eager_train/
│   ├── trace.json            chrome trace（逐次 kernel ts/dur/cat=kernel）
│   ├── meta.json             15 字段
│   └── kernel_details.csv    聚合（count/total/avg）
├── compile_eval/    compile_train/
│   └── + compile_debug/      fx_graph_readable/ir_pre/post_fusion/output_code
└── summary.json     含各组 kernel P50/P90（从 trace 提取）
```

**必附 kernel_invocations.csv**（invocation_idx/ts_us/dur_us/kernel_name/tid）：
GPU 方案 6.2 的分布对比需要逐次数据，kernel_details.csv 只有聚合口径算不了 P50/P90。
从 trace.json 的 `ph=X, cat=kernel` 事件直接提取。

## 指纹自检（check_align.py）

GEMM/step + attention/step + norm/step 与 GPU 基准比对（±2 容差）：
- PASS = 构型一致；FAIL ≠ 构型错误（先看 n_params 兜底）——融合策略差异
  （QKV 融合进 addmm、FA 吞手写 attention、backward grad-weight mm 计入口径）
  都会造成签名残差，逐项归因后写进 README 附给 GPU
- eager 组对照 eager 基准判 PASS/FAIL；compile 组的融合后次数仅供参考

## 方法论教训（为什么有这些检查）

- **LLaMA(小) eval batch 1 vs GPU 32**：模板没有 combo 参数，eval 复用了 train 口径。
  浪费一整轮采集+邮件往返。→ 检查 2 的由来
- **freqs_cis broadcast**：batch=1 能跑的代码 batch=32 未必能跑（unsqueeze 维度不够）。
  改 batch 后必须实际跑一遍 forward 验证，不能只看语法
- **LLaVA 视觉塔参与前向**：GPU text-only、NPU 喂了 pixel_values——跑的图都不一样，
  倍数无意义。→ 检查 4 的由来
- **同模板原则**：一个模型的多组数据尽量用同一模板同一次脚本产出（v7 教训：
  v6 的 eval 新/train 旧混搭被 GPU 问数据来源）

## 部署

- NPU 服务器（npu177 类）：`~/scripts/aligned_20261105/` 有全套（align_v4.py 采集器 +
  check_align.py 指纹 + 4 个模型模板）
- 模板契约：`build_args(device, combo=, dtype=) -> [args], ref, model, forward_fn, meta`
- 采集参数惯例：WU=3 ACT=10 REP=3（eval），train 首编慢时 WU=2 ACT=5 REP=2
- 并行任务必须独立缓存目录（TORCHINDUCTOR_CACHE_DIR/TRITON_CACHE_DIR），见
  memory: npu177-inductor-cache-isolation
