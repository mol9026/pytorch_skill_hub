---
name: npu-fusion-gap-analyzer
description: >-
  NPU/GPU 融合差距分析协议：trace 分桶归因、签名匹配陷阱、融合核解剖（反汇编定性）。
  当用户说"融合分析"/"核差距在哪"/"内网报告核验"/"单次比异常"/"为什么 GPU 快"，
  或拿到对比报告需要核验定性是否准确时使用。
  Use when analyzing NPU vs GPU fusion-level gaps: trace bucketing, signature
  matching pitfalls, fused-kernel dissection to verify report claims.
---

# npu-fusion-gap-analyzer：融合差距分析与报告核验

## 概述

解决的问题：对比报告（自己生成或外部回传）容易在三个地方失真——①分桶口径把大头藏进"其他"；②"单次比"当收益排序依据（忽略绝对量）；③kernel 名字里的 op 不代表核内真计算。本 skill 固化从 trace 到定性结论的完整链路，以及**核验外部报告**的方法。

沉淀自：2026-11 四模型融合分析（nanoGPT/LLaMA(小)/LLaVA），期间核验内网报告发现 2 处定性错误（LLaVA"matmul 下沉"实为 gather 退化 + transpose-copy 低效；LLaMA(小) 的 transpose 物化 93% 差距从签名匹配主分析漏掉）。

## 分析协议（五步）

### 第 1 步：trace 分桶归一

从 chrome trace 提取 `ph=X, cat=kernel` 事件，按 kernel 名分桶，**用 gcd(各桶调用次数) 反推 step 数归一为 μs/step**。桶至少分：GEMM / TritonFused / Attention / 逐元素/拷贝（含 Transpose/AsStrided 细分）/ Mask（不参与排序）/ AICPU 残留 / Other。

**坑**：Transpose 类 kernel 要单列——它们是 acl 层物化核，不是 Inductor 融合核，签名匹配进不了表，但可能占 kernel 差距 90%+（LLaMA(小) 实测：transpose 2470μs/step ≈ GPU 全部 kernel 时间）。

### 第 2 步：设备侧差距分解（分母先算）

kernel 总差距 = Σ(各桶 NPU) − Σ(各桶 GPU)。**先看各桶差距占比，再决定下钻顺序**——不要按"单次比"排序。LLaMA(小) 实例：融合核单次比 2.81× 看着吓人，但绝对差距只占 14%；transpose 零次比（GPU 是 0）占 93%。

### 第 3 步：签名匹配（按内网口径但知其边界）

同 shape 同算子序列的融合组，NPU/GPU 单次成本对比。**已知边界**：
- gemm token 被剔除 → 含真 GEMM 的组不可比
- 小形状（几 μs 级 workload）下 NPU 单核固定开销占比放大，单次比虚高——此时看组合计绝对量（LLaMA(小) 推理组：单次比 1.15-4.24×，合计反而 NPU 省）
- NPU-only / GPU-only 组是策略差异信号，但先看规模再定性（LLaMA(小) NPU-only 掩码组 0.3ms/step 是路径差异非低效）

### 第 4 步：融合核解剖（定性"名字里的 op 是不是真计算"）

对可疑大核，用 1 层裁剪构型 + `TORCH_COMPILE_DEBUG=1` 编译（32 层太慢就编 1 层验证机制），从 `output_code.py` 读三样东西：
1. **`Original ATen` 注释链**——核覆盖的 aten 序列
2. **Graph fragment 的 PlaceHolder**——`%mm_N = PlaceHolder` 表示真 mm 是 extern 传入的，核内只有梯度重分配（view/reshape/permute/clone）
3. **核体结构**——`tl.dot`（真 GEMM）/ `tl.sum + tl.range`（归约）/ 纯 load+store（数据搬运）/ `broadcast_to + maximum(offset)`（gather 模式，ascend 上常退化）

**实例**：LLaVA 两个"吞 matmul"的核（950μs/537μs）解剖后核内 0 处 tl.dot——真 mm 走 extern 34 处；950μs 核是 RoPE backward 的 broadcast negative-offset gather 退化，537μs 核是 transpose-copy（理论 19μs 实测 537μs）。据此推翻"拆出 matmul"方案，改为上报 gather/transpose 效率。

### 第 5 步：写法层 A/B 定案

对可写法消除的项做 A/B（同数值校验）：
- reshape vs contiguous+view：多次实测无差异（acl 层物化代价相同）
- bmm 内部转置 vs 显式物化：内部消化优 25%
- 图内 lazy-init：**反模式**（引入分支致图复杂化，LLaMA(小) 静态 mask 倒退 65%）——预计算放图外

每条结论落到 json 定案文件（evidence/<item>_verdict.json），格式：实验/结论/剩余归属。

## 外部报告核验清单

拿到报告（内网回传/他人分析）先过五问：
1. 分桶里有没有"其他"占比 >20%？→ 有则先拆桶
2. 收益排序用的是单次比还是绝对量？→ 单次比排序必错（固定开销放大）
3. kernel 名字含关键 op 就当真计算了？→ 必须解剖核体（PlaceHolder/tl.dot 判别）
4. transpose 类去哪了？→ 签名匹配表里没有 = 可能漏掉最大项
5. "拆除/下沉"类动作有没有核对核内是否真的含该计算？→ LLaVA 案例：matmul 本体早就在 extern

## 方法论教训（已证伪/踩坑台账）

1. **签名匹配的分母陷阱**：剔除 gemm token 后，不在匹配表里的 transpose 物化成了盲区——LLaMA(小) 93% 设备侧差距漏报
2. **单次比 ≠ 收益**：小形状下 NPU 固定开销放大，单次比 2.81× 的组合计差距只占 14%
3. **kernel 名 ≠ 核内容**：`matmul_backward` 在融合核名里只表示梯度重分配经过此核，真 GEMM 可能在 extern
4. **broadcast negative-offset gather 是 ascend 性能陷阱**：`(-64)+idx` 寻址模式退化（同族教训：T5 scalar gather 279→30μs）
5. **图内 lazy-init 反模式**：首调初始化分支进编译图 → 图复杂化，实测倒退 65%；预计算必须在图外（build_args/init 阶段）
6. **autotune 噪声判定**：inductor 的 aggresive/fasta autotune 对小 workload 均在 ±2% 噪声内——先确认差距是 tile 选择还是代码生成质量（核解剖），再决定调 config 还是上报
7. **1 层裁剪验证机制**：N 层模型编 1 层 + TORCH_COMPILE_DEBUG，几分钟拿到全链 debug 图，避免全量编译等待

## 部署

- 分桶脚本模式：读 trace.json → cat=kernel → 按名分桶 → gcd 归一 → json 输出（参考 `~/evidence/o2_copy_audit/copy_audit.json` 结构）
- 核解剖环境：NPU 服务器 + TORCH_COMPILE_DEBUG=1 + TORCHINDUCTOR_CACHE_DIR 独立目录（并行任务隔离，见 npu177-inductor-cache-isolation）
- 输出物：合成报告（markdown）+ 定案 json 集 + 对外部报告的核验附注
- 相邻 skill：npu-perf-optimization-playbook（拿到定性后怎么优化）、npu-align-gpu-format（数据从哪来）
