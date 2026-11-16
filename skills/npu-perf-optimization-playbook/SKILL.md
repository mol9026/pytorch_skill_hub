---
name: npu-perf-optimization-playbook
description: >-
  NPU torch.compile 性能优化的完整方法论：主机侧(P0)/单算子(P1)/融合质量(P2)
  三层归因框架 + 每层的测量手段 + 已证伪方向清单（防止重走弯路）。
  当用户说"性能优化"/"提升加速比"/"分析 dev_gap"/"和 GPU 差距在哪"，
  或拿到 GPU 反馈要制定优化计划时使用。
  Use when planning or executing NPU torch.compile performance optimization
  (host-side dispatch, per-op efficiency, fusion quality) against GPU baselines.
---

# npu-perf-optimization-playbook：NPU 性能优化打法

## 概述

解决的问题：性能优化容易变成"试一堆 config 看哪个快"。本 playbook 固化
2026-11 四模型优化的完整归因框架：先分层定量，再定向动作，每层有明确的
"应用侧能做到哪、剩余归谁"的判定标准。

## 三层归因框架

### P0 主机侧（dev_gap = 1 - Σkernel/设备跨度）

**测量**：trace.json 里设备空闲占比；CPU 单算子成本（Σcpu_op ÷ op 数）；
extern dispatch 次数/step。

**已验证的动作**（按收益排序）：
| 动作 | 收益 | 前提 |
|---|---|---|
| cpp_wrapper=True | eval -5.1% | 无副作用，必开 |
| epilogue_fusion=True | eval -2.8% | 无副作用，必开 |
| aggressive_fusion | **+2.4% 反向** | 禁用（over-fusion 反例） |

**应用侧天花板判定**（2026-11 定案，防止重测）：
- extern dispatch 次数是图结构决定的（手写模型小 op 切分），config 层不可减
  → 只能改模型写法（若允许偏离基准模型）
- 下发/执行重叠已饱和：30 步连续提交 device 跨度 ≈ sync-per-step wall
  （6.198 vs 6.17ms）→ 不需要再测异步队列
- npu._C runtime submit 96-134μs/op 是 CANN 层 → 上报，应用侧无解

### P1 单算子效率（dev_gap 低时 E2E≈kernel）

**关键判别实验**：同构不同 dtype 对照——fp32 反超/fp16 落后 ⇒ 瓶颈在 fp16
实现路径而非算力（llama16h：fp32 train 0.70x 反超 vs fp16 eval 1.16x 落后）。

**layout 转换溯源方法**：compile_debug 的 fx_graph_readable.py 里
`# Backward of forward node: File: <源码>:<行> in forward, code: <代码>`
注释直接给出每个 transpose 的源码行——LLaVA 226 个节点全部来自
modeling_llama.py L254/255/256（qkv .view().transpose(1,2)），HF 标准写法
应用层绕不开 → 上游 attention 实现问题。

### P2 融合质量（融得比 GPU 快，不是融得多）

**签名匹配法**：同 shape 同算子序列的融合组单次成本 NPU/GPU 对比。
- 已证可达性反例：mul+silu 0.61x（NPU 快 40%）→ 差距是实现问题非架构天花板
- 构建敏感 vs 实现差距的判别：换 torch_npu 构建复测——LN 组随 git54e365d→
  git14dc54e 从 71.8→9us（构建缺陷）；GELU-tanh 9.84us 不变（真实现差距）

**GELU-tanh 四路对比法**（判定应用层是否还有空间）：
compile 融合 9.84us < F.gelu eager 21.6 < bare-triton 51 < eager 展开 187
→ 融合已是最快路径，tile 全扫无改善 → 上报算子实现。

## 已证伪方向（不要重走）

1. ❌ 全部关闭 reduction fusion（H2 实验）：launch 数爆炸，E2E 反而差
2. ❌ aggressive_fusion：+2.4%
3. ❌ 异步队列深度/双 stream：已串行饱和（见 P0）
4. ❌ LN 回退 CANN 原生算子（报告 A 建议）：新构建下 Triton LN 9us 已优于
   CANN LayerNormV3 11.65us——该建议基于缺陷构建的数据，已过时
5. ❌ 复数 RoPE 换实数：train 重入缺陷与 RoPE 无关（G 变体证明）
6. ❌ donated_buffer=False / 禁 AOTAutogradCache / 禁 fx cache / dynamo.reset：
   均不解决 train 重入缺陷（真因=KV cache 切片写回）

## 缺陷速查（遇到类似症状先查这里）

| 症状 | 根因 | 解法 |
|---|---|---|
| 第二次 fwd+bwd 崩 "backward a second time" | KV cache 切片写回进 compile 图 | 去 cache 写回（train 语义等价）或逐层 compile |
| ≥3 层整图 cos 骤降 | git54e365d 构建缺陷 | 换 git14dc54e+ |
| 清缓存后 tuned_mm TypeError | select_algorithm 签名漂移 | 补 4 参数（diff 在 report_pkg） |
| LN/归约融合 kernel 慢一个量级 | 同构建缺陷（或老 triton-ascend） | 先查构建版本 |
| 归约融合核慢 100×+ 且 wall 几乎全在它 | 单 tile 归约退化（跨硬件，A2/A5 同病） | 核解剖定位（npu-fusion-gap-analyzer 五点协议）→ 上报 autotune 修复；应用层可试 native RMSNorm 替换绕行 |
| 小模型 compile wall 远大于 kernel 时间 | host 下发开销（A5 特有 ~19.8μs/launch，A2 1.6μs） | graph 模式（注意 FA 不可 capture 限制，见 npu-env-gate）→ 移交下发路径 |
| profiler 里 kernel 时长比 E2E 差分推算的大数倍 | msprof/Kineto 序列化放大 | 见下方口径纪律 #6 |

## 口径纪律（2026-11-13 增补，A5 轮实证）

1. **profiler 放大倍率必须校准**：msprof/Kineto 序列化会放大 kernel 时长——
   实测 A2 ≈2.5×、A5 ≈2.6×（profiler trace 层均 vs 多层数 E2E 差分推算的层均）。
   per-call 数字跨平台/跨 profiler 版本对比前先校准；对外报数优先用
   无 profiler 的 wall 直测 + 时间占比，profiler 数字注明"含放大"
2. **干净口径差分法**：想知道"每层真实成本"又不想吃放大——跑 1/2/4 层三档
   E2E 直测（无 profiler），相邻层数相减得层际边际（实测 A5 fp16 train 6.3-6.5ms/层，
   与 50 层 profiler 推算的 16.7ms/层相除即得放大倍率）
3. **per-call 一律 total/count 直算**：聚合表中"现成的 avg 列"可能含生成期 bug
   （A5 曾 avg 列 10× 偏小，16 组全中招）——用 total÷count 重算并做
   `avg×count≈total` 自洽校验（1% 容差），不一致即数据管线有 bug，先修管线再分析
4. **跨平台 count 口径**：A2 类脚本 count=trace 事件总量；A5 初版 count=每 step
   （floor 截断）——两个口径混用会让 launch/step 差一个数量级。列名显式化
   （`count_per_step`/`total_us_per_step`/`avg_us_per_call`）+ 文档注明
5. **compile 倍数的适用范围**：平台侧缺陷未修复时，compile 倍数只能作
   "缺陷放大倍数"与"修复验收基线"，不能对外当平台性能——平台能力表述用 eager 读数
6. **dtype 标注以实跑为准**：模板默认参数可能与标注不符（llama1_meta 曾标 fp16
   实跑 fp32，被内网复核发现）——meta.json 的 dtype 从实际模型参数读取，不抄模板注释

## 部署

- 测量脚本：`~/scripts/aligned_20261105/`（align_v4.py 含完整采集-计时-profile 流程）
- 证据模板：`~/evidence/p0_*_verdict.json`（每个定案的 json 格式）
- 完整背景：GPU 侧原始指南与执行状态表存放在项目交付文档
  （00_交付文档/4模型性能优化项目_202611/，个人交付目录，非本 hub）；本 skill
  的 knowledge 已内联关键结论，脱离那些文档可独立使用
