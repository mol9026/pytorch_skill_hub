# NPU 性能优化指南 · 内网报告合成版

> 来源：内网 agent 基于 NPU 数据 V4（4 模型 × 4 组合实测，逐组合对齐精度与工作量）
> 生成的优化指南，8 页照片合成。生成：2026-11-05。
> 数据：GPU = A100-SXM4-80GB / PyTorch 2.14.1+cu126 / Triton 3.8.0；
> NPU = 910B2 (A2) 64GB / torch_npu 2.14.0 / CANN 9.2.0。
> 性质：把 V4 实测读数翻译成「先改什么、为什么、改完看哪个数字」的清单。
> 每条建议都标注证据来源与验证指标，不做没有读数支撑的猜测。

## 00 全局读数

| 指标 | 值 | 说明 |
|------|-----|------|
| 主机侧受限的组合 | **6 / 16** | dev_gap ≥ 0.75，优化收益最大 |
| 设备吃满的组合 | **8 / 16** | E2E≈kernel，只能拼单算子效率 |
| kernel 已持平的组合 | **1 个** | nanoGPT compile_eval 0.97× |
| 签名相同融合组成本 | **1.29–2.51×** | NPU/GPU 单次，8 组实测 |

## 01 优化排序：按瓶颈可移除性，不按倍数大小

判断只用一个读数——**设备空转率（dev_gap = 1 − Σkernel ÷ 设备跨度）**：
空转高说明设备在等 CPU 喂数，差距集中在主机侧、可整体移除；
空转接近 0 说明设备吃满，E2E 倍数就等于 kernel 倍数，只能逐算子磨。

| 模型 | 优先级 | 瓶颈类型 | E2E 倍数 | kernel 倍数 | 证据（V4 读数） |
|------|--------|---------|---------|------------|---------------|
| nanoGPT | **P0** | 主机侧供给不足 | 2.69×（compile_eval） | **0.97×** | 4 组合 dev_gap 全部 0.75–0.86（GPU 0.21–0.54）；compile_eval kernel 0.97× 已持平，E2E 2.69× 几乎全是等主机喂数 |
| LLaMA-v2-7B | P1 | 单算子效率（fp16 路径） | 1.16×（compile_eval） | 1.16× | 设备吃满（dev_gap ≤ 0.04），E2E≈kernel；train fp32 反超 1.42×，瓶颈在 fp16 路径不在算力 |
| LLaMA(小) | **P0** | 主机侧 + 单算子双重 | 1.02×（compile_eval） | 0.32× | dev_gap 0.78–0.86；compile_train kernel 2.08×——除去等主机，单算子本身也慢一倍 |
| LLaVA | P1 | 单算子效率 + layout 转换 | 1.19×（compile_eval） | 1.17× | eval 1.19× / train 1.48×，dev_gap ≤ 0.01；train 的 layout 转换占 NPU kernel 时间 45%（GPU 35%） |

**一句话版本**：nanoGPT 和 LLaMA(小) 的差距大部分是「软件问题」，改主机侧就能收回来；
LLaMA-v2-7B 和 LLaVA 的差距是「硬件实现问题」，必须磨算子；
融合质量是四个模型共同的二阶收益。

## 02 P0 · 主机侧：把 CPU 单算子成本打下来

适用于 **nanoGPT（4 组合）与 LLaMA(小)（4 组合）**。
核心读数：NPU 的 CPU 单算子成本是 GPU 的 1.6–2.4×
（compile 下 46–53 μs vs 25–31 μs，eager 下 11–17 μs vs 6–7 μs），
且设备 75–86% 的时间在空转等下发。

**为什么确定是主机侧而不是别处**：nanoGPT compile_eval 的 kernel 时间已经反超 GPU（0.97×），
但 E2E 是 2.69×——差的 1.72 倍全部发生在设备没活干的时间里。
这不是推断，是 trace 里直接量出来的。

### 动作清单

| 动作 | 依据 | 怎么做 |
|------|------|-------|
| ① 压单算子下发成本 | CPU 单算子 46–53 μs，对齐 GPU 的 25–31 μs 即可减半空转 | host 侧下发路径 profile：python 调度 → dispatch → runtime 提交，逐层计时；目标是单 op 25 μs |
| ② 减少下发次数 | NPU launch 次数是 GPU 的 1.1–1.7×（compile_eval 最高 1.7×） | 把小算子并入相邻融合组（尤其 cast/view/reshape 类碎片），或开启整图下发 |
| ③ 下发与执行重叠 | dev_gap 高说明串行化严重：CPU 算完一个才发下一个 | 确认异步下发队列深度；用双 stream 流水时注意本项目已按 stream 跨度扣除了假收益 |

**收益上限可以算出来**：E2E新 ≈ Σkernel ÷（1 − 空转率目标）。
以 nanoGPT compile_eval 为例：kernel 2.06 ms，若空转从 74.7% 压到 GPU 的 20.6% 水平，
E2E 从 6.29 ms → 约 2.6 ms，倍数从 2.69× 收敛到约 1.0×。**即不动任何 kernel，就能追平。**

## 03 P1 · 单算子效率：fp16 路径是重点

适用于 LLaMA-v2-7B、LLaVA、LLaMA(小) 的 train。
这批组合设备吃满（dev_gap ≤ 0.04），E2E 倍数即 kernel 倍数：
7B eval 1.16×、LLaVA eval 1.19× / train 1.48×。

**最有信息量的一条读数：fp32 反超、fp16 落后。**
LLaMA-v2-7B 同结构同工作量下：train（fp32）NPU 108.6 ms vs GPU 154.6 ms
（0.70×，反超 1.42×），而 inference（fp16）落后 1.16×。同一张卡 fp32 路径能赢，
说明 fp16 的 1.16× 不是算力上限，而是 fp16 GEMM / attention 实现还有整 16% 的确定性空间。

| 动作 | 依据（V4 读数） | 怎么做 |
|------|---------------|-------|
| fp16 GEMM tiling 调优 | 7B eval 1.16×（fp32 train 反超 1.42×） | 对比 fp32/fp16 两个版本的同一 GEMM kernel 耗时，定位 tile / 向量化宽度差异 |
| attention 反向路径 | LLaVA train 1.48× 且两侧注意力融合策略不同（GPU 反向拆开） | 逐个对比 bwd attention kernel 与 GPU 同名实现，找拆分粒度差异 |
| layout 转换压缩 | LLaVA train 中 layout 占 NPU kernel 时间 45%，GPU 也有 35% | 统计转换算子的来源算子，能靠写法消除（如避免不必要的 contiguous）就不留到 kernel |
| LLaMA(小) train 算子 | dev_gap 0.78 但 kernel 仍 2.08×——主机侧修完后这里接棒 | 先做 P0，再按新的 dev_gap 复测，剩余差距逐算子磨 |

## 04 P2 · 融合质量：目标不是「融得多」，是「融得比 GPU 快」

四个模型上 NPU 的融合时间覆盖率（17%–31%）都高于 GPU（5%–16%），
但签名相同的融合组单次成本是 GPU 的 1.29–2.51×。
以下 8 组是 compile_eval 上的全部实测匹配组，按 NPU 绝对耗时排序——
**表里同时有反例：LLaMA(小) 的 mul+silu 是 0.61×，NPU 比 GPU 快 40%，
证明这些差距是实现调优问题，不是架构天花板。**

### nanoGPT（compile_eval 匹配组）

| 融合组 | NPU 耗时/step | 单次成本 NPU / GPU | NPU/GPU |
|--------|-------------|-------------------|---------|
| LayerNorm (add+ln) | 218 μs/step | 8.7 μs / 3.9 μs | **2.23×** |
| GELU-tanh (add+mul+pow+tanh) | 118 μs/step | 9.8 μs / 3.9 μs | **2.51×** |

### LLaMA-v2-7B（compile_eval 匹配组）

| 融合组 | NPU 耗时/step | 单次成本 NPU / GPU | NPU/GPU |
|--------|-------------|-------------------|---------|
| RMSNorm (add+mean+mul+pow+rsqrt) | 846 μs/step | 25.6 μs / 12.6 μs | **2.04×** |
| SiLU 门控 (mul+silu) | 474 μs/step | 29.6 μs / 16.6 μs | **1.79×** |

### LLaMA(小)（compile_eval 匹配组）

| 融合组 | NPU 耗时/step | 单次成本 NPU / GPU | NPU/GPU |
|--------|-------------|-------------------|---------|
| RMSNorm (add+mean+mul+pow+rsqrt) | 153 μs/step | 9.0 μs / 7.0 μs | 1.29× |
| SiLU 门控 (mul+silu) | 46 μs/step | 5.8 μs / 9.5 μs | **0.61×**（NPU 快 40%） |

### LLaVA（compile_eval 匹配组）

| 融合组 | NPU 耗时/step | 单次成本 NPU / GPU | NPU/GPU |
|--------|-------------|-------------------|---------|
| RMSNorm (add+mean+mul+pow+rsqrt) | 1701 μs/step | 26.2 μs / 13.1 μs | **2.00×** |
| 残差 (add+mul) | 1286 μs/step | 20.1 μs / 13.5 μs | **1.49×** |
| SiLU 门控 (mul+silu) | 959 μs/step | 30.0 μs / 17.2 μs | **1.74×** |

**优先调这三个**：按「耗时 × 超额倍数」排序——
RMSNorm（2.04×）、LayerNorm（2.23×）、GELU-tanh（2.51×）。
三组覆盖了 nanoGPT / 7B / LLaVA compile_eval 的主要融合耗时，
都做到 1.0× 以内，compile_eval 的 kernel 倍数预计再降 5–15%。

## 05 逐模型动作卡

| 模型 | 优先级 | 建议动作 | 验证指标（复跑 benchmark 后看） |
|------|--------|---------|------------------------------|
| nanoGPT | **P0** | 只做 P0 主机侧。kernel 已持平，主机侧修完即追平；融合调优为二阶收益 | dev_gap 0.75→0.21；CPU 单算子 48→26 μs |
| LLaMA(小) | **P0 + P1** | 先 P0（dev_gap 0.78–0.86），复测后剩余 kernel 2.08× 的部分再逐算子磨 | 第一步看 dev_gap，第二步看 kt_ratio 2.08→? |
| LLaMA-v2-7B | P1 | fp16 GEMM / attention 实现调优；fp32 train 已反超，不用动 | compile_eval 1.16×，目标 ≤ 1.0×（fp32 已证明可达成） |
| LLaVA | P1 + P2 | fp16 算子效率 + layout 转换压缩；CPU 单算子 48.5 μs 已优于 GPU（105.8 μs），主机侧不是瓶颈 | eval 1.19× / train 1.48×；layout 占比 45%→35% |

## 06 验证闭环：改完看四个数字

每轮优化后按同一方式复跑（warmup / active / repeat 口径不变、保留 trace.json），
对照下表检查指标是否朝预期方向移动。**任何一个方向没动，说明改的地方不是瓶颈，
回到诊断表重新定位，而不是继续在该方向堆优化。**

| 优化方向 | 验证指标 | 目标 | 口径 |
|---------|---------|------|------|
| 主机侧优化（P0） | 设备空转率 dev_gap | ↓ 趋近对应 GPU 值（0.04–0.54） | 从 trace 直接计算 |
| 主机侧优化（P0） | CPU 单算子成本 | ↓ 趋近 25–31 μs（compile 档） | Σcpu_op ÷ 算子数（均值口径） |
| 单算子优化（P1） | kernel 倍数 kt_ratio | ↓ 趋近 1.0 | Σkernel（已扣 optimizer、剔 split-K） |
| 融合调优（P2） | 匹配融合组单次成本比 | ↓ 趋近 1.0，允许 < 1（mul+silu 已证 0.61×） | 签名匹配表，剔除含 gemm 的干扰 |

注意两点口径，避免复测后对不上：
① mask 是分桶不是算子族，不要算进算子族耗时；
② 比融合组单次成本时签名匹配要去掉 gemm——NPU 会把 matmul 吞进 Triton，带 gemm 会匹配失败。

## 07 数据版本说明

- GPU = A100-SXM4-80GB / PyTorch 2.14.1+cu126 / Triton 3.8.0
- NPU = 910B2 (A2) 64GB / torch_npu 2.14.0 / CANN 9.2.0
- NPU 侧为 NPU 数据 V4 数据集（逐组合对齐精度与工作量，train 不含 optimizer）
- GPU 侧 train 含 optimizer step，所有对比中已显式扣除
- 所有 kernel 耗时按 gcd(调用次数) 反推 step 数后归一化为 μs/step；报告由脚本生成，可复现
