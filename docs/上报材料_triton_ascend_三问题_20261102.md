# triton-ascend / torch_npu 问题上报材料包（四问题合一）

> 生成：2026-11-02 | 定稿更新：2026-11-05 | 环境：Ascend 910B2 (A2) 64GB / CANN 9.2.0 / torch 2.14.0+cpu / torch_npu 2.14.0+git54e365d / triton-ascend 3.6.0
> 对照栈 A：CANN 9.1.0 / torch_npu 2.14.0.dev+git1b64dad（同硬件、同模型、同脚本）
> 对照栈 B：CANN 9.2.0-beta.2 / torch_npu 2.14.0+git14dc54e（**独立机器 910B4、独立安装、独立构建**，交叉验证已跑，见下方「安装错误排除」节）
> 联系：z00599499（mol9026）

## 结论速览（2026-11-05 定稿）

| 问题 | 定性 | 状态 |
|---|---|---|
| 一：LN/RMSNorm 融合 kernel 回退 7~23x | **torch_npu git54e365d 构建缺陷** | **git14dc54e 构建已修复**（同 CANN 9.2.0 线） |
| 二：≥3 层整图精度 FAIL | 同上（同一构建缺陷的两面） | **git14dc54e 构建已修复**（3 层 cos 0.999997 PASS） |
| 三：select_algorithm 签名漂移 | torch_npu 未跟进 torch 2.14 上游签名 | 本地已修（补 4 形参 + **kwargs），建议随下一版收敛 |
| 四：train 图重入崩溃（KV cache 切片写回触发） | triton_experimental 后端 aot_autograd saved-tensor 管理 | **H 系列二分锁定触发点**；workaround = H1 式改写（train 去 cache 写回）或逐层 compile；需上游修复 slice-view mutated arg 处理 |

**关键证据链**（交叉验证，独立机器 910B4 + 独立安装 + 独立构建 git14dc54e，CANN 9.2.0-beta.2）：
- 3 层整图 cos：我方 0.823 FAIL ↔ 交叉 **0.999997 PASS**
- LN 融合 kernel：我方 ~70 μs ↔ 交叉 **3.6 μs**（甚至优于 9.1.0 的 6.7 μs）
- 同为 CANN 9.2.0 线、同为 Triton-Ascend 路径 → 排除 CANN 9.2.0 全线问题，收敛到 **git54e365d 构建的打包/编译缺陷**
- 我方换装 git14dc54e 后：3 模型（nanoGPT / LLaMA(小) / LLaVA）整图 g13 精度全 PASS，LN kernel 恢复正常

**对我方工作的净影响**：换装 git14dc54e 后问题一、二在我方环境即视为关闭；性能对比应以 git14dc54e + CANN 9.2.0-beta.2 基线为准。问题三为独立环境修复项，已随环境交付。

## 安装错误排除（交叉验证，2026-11-02 补充）

为排除"我方 9.2.0 环境安装错误"的可能，在**另一台物理机（910B4）、另一套独立安装、另一个 torch_npu 构建**（git14dc54e，容器 npu-versioned:cann92-allpass-20261026，CANN 9.2.0-beta.2）上跑了同样的复现：

| 测试 | 910B2@CANN9.2.0/git54e365d（我方） | 910B4@CANN9.2.0-beta.2/git14dc54e（交叉） |
|---|---|---|
| 2 层整图 cos | 0.999998 PASS | 0.999998 PASS |
| **3 层整图 cos** | **0.823 FAIL** | **0.999997 PASS** |
| LN 融合 kernel | ~70 μs | **3.6 μs** |

**解读（2026-11-05 更新）**：交叉环境（也是 9.2.0 线、同为 Triton-Ascend 路径）上精度与 LN kernel 性能均正常，且我方换装 git14dc54e 后三项全恢复——**最终归因：torch_npu git54e365d 构建缺陷，非 CANN 9.2.0 问题，非 triton-ascend 能力问题**。两个问题（kernel 回退 + 精度缺陷）在该构建上同时存在、换构建同时消失，指向同一构建期缺陷的两面。

---

## 问题一：torch_npu git54e365d 构建 LN/RMSNorm 融合 kernel 性能回退（7~23x）【已定位，换构建即修复】

### 现象
同一硬件（910B2）、同一模型构造、同一采集脚本，CANN 9.1.0 → 9.2.0 + git54e365d 构建后，同名 Triton 融合 kernel 单次耗时回退 7~23 倍：

| kernel（同一条融合） | CANN 9.1.0 | CANN 9.2.0 | 回退 | GPU A100 参照 |
|---|---|---|---|---|
| `add+native_layer_norm+view`（nanogpt train, shape[64,768]） | 6.72 μs | 72.7 μs | **10.8x** | 3.8 μs |
| `add+LN+LN_backward+view`（nanogpt train） | 10.36 μs | 72.7 μs | **7.0x** | 3.5 μs |
| `_to_copy+add+matmul+mean+pow+rsqrt`（llama16h eval, RMSNorm 融合） | 31.76 μs | 735.1 μs | **23.1x** | 6.78 μs |

### E2E 影响
- llama16h（16L Llama 构造, bs1 seq512 fp16）eval 加速比：9.1.0 **1.378x** → 9.2.0 **0.691x**（负加速）
- nanogpt eval/train 的 LN 融合组占 kernel 时间 40%+
- 容器交叉验证：torch_npu 2.16.0+git111ec0d + CANN 9.2.0（同事镜像）下 llama16h eval 恢复 1.188x —— 排除模型/脚本因素，锁定 torch_npu/triton-ascend 配 CANN 9.2.0 的组合

### 附带发现：融合器行为退化
9.1.0 上 llama16h eval 的 extern 零散算子仅 4 类（attention/cat/embedding/logical_and——天然不可融合项）；9.2.0 上 extern 暴涨到 33 类（Mul/Add/Cast/ReduceMean/Rsqrt 全部拆散裸跑）。
（注：交叉环境 beta.2 无此现象，同样收敛到特定组合。）

### 复现
```python
# 任意含 LayerNorm/RMSNorm 的模型 + torch.compile(options={"npu_backend": "triton_experimental"})
# 对比 CANN 9.1.0 与 9.2.0 的 kernel_details.csv（Kineto trace 均可）
# 关键 kernel 名：triton_unk_fused_add_native_layer_norm*
#               triton_unk_fused__to_copy_add_matmul_mean_mul_pow_rsqrt*
```
数据文件：`nanogpt_{compile_train,compile}/kernel_details.csv`（双栈各一份）、`llama16h/analysis_stats.json`（9.1.0）、同目录 trace.json。

---

## 问题二：git54e365d 构建 ≥3 层 Transformer 单图编译产生数值错误（精度缺陷）【已定位，换构建即修复】

### 现象
Llama 构造（随机权重 fp16 bs1）+ `torch.compile(options={"npu_backend": "triton_experimental"})`，**在 git54e365d 构建上**：

| 层数（单图） | logits cos(vs eager) |
|---|---|
| 1 层 | 0.999999 PASS |
| 2 层 | 0.999998 PASS |
| **3 层** | **0.823 FAIL（稳定复现）** |
| 16 层 | 0.634 FAIL |

误差特征：与 token 位置、输入内容无关的均匀偏差；非缩放、非低秩；NaN 风险随层数增大。

### 隔离矩阵（全部单测 PASS → 缺陷在跨 kernel 运行时交互）
- 单层 forward compile（任意层）PASS；两两组合层 PASS；三层逐层分开 compile PASS
- 任意位置插入 graph_break 整图立即恢复 PASS
- rotary 融合 kernel、norm 融合 kernel（3/5 输入）、mask 构造 kernel 独立单测全 PASS
- bare-triton in-place rotary 双 buffer 连续调用 PASS
- 整图 13 个 triton kernel 逐一静态解剖（q/k in-place rotary、neg/cat rotate_half、FA 实参、norm 自读回链）全部语义正确

### 最可疑方向
同 stream 上 triton in-place kernel（q/k rotary 写回 q/k buffer）与 extern `npu_fusion_attention_v3` 之间的内存可见性/执行顺序；层数越多 FA 越多越易触发。

### 最小复现
```python
import torch, torch_npu
from transformers import LlamaConfig, AutoModelForCausalLM
torch.manual_seed(42)
cfg = LlamaConfig(num_hidden_layers=3)          # 3 层即触发
m = AutoModelForCausalLM.from_config(cfg).to("npu", torch.float16).eval()
m.config.use_cache = False
torch.manual_seed(123)
ids = torch.randint(0, cfg.vocab_size, (1, 128), device="npu")
attn = torch.ones_like(ids)
with torch.no_grad():
    ref = m(input_ids=ids, attention_mask=attn).logits
c = torch.compile(m, options={"npu_backend": "triton_experimental"})
with torch.no_grad():
    out = c(input_ids=ids, attention_mask=attn).logits
# cos(ref, out) ≈ 0.82
```
注意：PR #47261（reduction in-place 消除）已在环境中且生效（mutated_arg_names=[]），与本缺陷无关。

### 规避
任意位置 graph_break 或逐层 compile 均可恢复精度（有性能代价）。

**根治**：换 git14dc54e 构建（见结论速览）。以下复现与隔离矩阵保留，供构建侧回溯 git54e365d 缺陷根因使用。

---

## 问题三：select_algorithm 签名漂移（附带环境修复，建议随下一版收敛）

`torch_npu/_inductor/select_algorithm.py` 的 `patch_algorithm_selector.__call__` 未接收上游 torch 2.14 新增的 `best_config_future/is_collective/min_speedup_threshold/benchmark_with_cudagraphs` 参数 → `tuned_mm` 走 multi-template 路径时 `LoweringException: TypeError`。清空 inductor 缓存后必现。
已本地修复（签名补 4 形参 + **kwargs），备份与 diff 可提供。

---

## 问题四：triton_experimental train 图重入缺陷（KV cache 切片写回触发）【新增 2026-11-05】

### 现象
`torch.compile(options={"npu_backend": "triton_experimental"})` 编译含 **KV cache 切片原地写回**的模型（Meta llama 原版写法）后，第二次 forward+backward 稳定崩溃：

```
RuntimeError: Trying to backward through the graph a second time (or directly access
saved tensors after they have already been freed). ... Specify retain_graph=True ...
```

- 第一次 fwd+bwd 正常，第二次开始必崩（batch=1 与 32 均触发，与内存无关）
- 报错带 `donated buffers` 相关行为：backward(retain_graph=True) 时报
  `This backward function was compiled with non-empty donated buffers which requires
  create_graph=False and retain_graph=False`
- 已排除：AOTAutogradCache（禁用后照炸）、fx graph cache（禁用后照炸）、NPU 内存压力
  （batch=1 触发）、输入复用（每次 clone tokens 照炸）、loss 写法（sum/randn 均炸）、
  dynamo.reset（无效）、复数 RoPE（换实数 rotate_half 照炸）

### 触发点（H 系列二分锁定）

| 变体 | 改动 | 结果 |
|---|---|---|
| **H1** | **去掉 `cache_k[:bsz, pos:pos+seq] = xk` 切片写回（keys/values 直接用当前值）** | **3 连 fwd+bwd 全过 NO_BUG** |
| H2 | 去 causal mask | 仍炸 |
| H3 | RMSNorm→标准 LayerNorm | 仍炸 |
| H4 | 手写 attention→sdpa | 仍炸 |
| G | 复数 RoPE→实数 rotate_half | 仍炸 |
| TEST5 对照 | nanoGPT（无 cache 写回，HF 标准 LN） | 3 连全过 NO_BUG |

**结论：触发条件 = KV cache 的 slice-view 原地写回（copy_ into slice）进入 compile 图。**
图重入时该 mutated slice buffer 被当作跨调用共享状态，第一次 backward 释放 saved tensors
后，第二次 forward 复用缓存图即引用已释放内存。HF/transformers 系模型（nanogpt/
llama16h/llava）无此写法，不受影响；Meta llama 原版（llama1_meta）必触发。

### 最小复现
```python
# Meta llama Attention.forward 中的这三行即触发点：
self.cache_k[:bsz, start_pos:start_pos+seqlen] = xk
self.cache_v[:bsz, start_pos:start_pos+seqlen] = xv
keys = self.cache_k[:bsz, :start_pos+seqlen]
# 完整模板：scripts/puncture_args/llama1_meta_args.py（8 层构型）
# 复现脚本：/tmp/probe_train_h.py 变体 H1（对照）/ 原版（触发）
```

### 规避 / workaround
- **H1 式改写**：train 场景（batch 全量前向，无增量解码）keys/values 不需要 cache 写回，
  直接用当前 step 的 xk/xv——语义完全等价，LLaMA(小) 模板已按此准备 train 版
- 或对该模型逐层 compile / graph_break（有性能代价）

### 建议
triton_experimental 后端对 slice-view 原地写回（aten.slice_scatter / copy_ 路径）的
aot_autograd saved-tensor 管理需要修复； donated buffer 与 mutated slice 的组合
在图重入时行为错误。GPU/CUDA 同代码为标准 train loop 不受影响。

---

## 附：本环境其他待收敛项
- `torch_npu/_inductor/triton_experimental/fx_passes.py` `can_merge_dims` 相邻轴守卫（issue #5209 / PR #47232）——本环境重装后遗漏恢复，已补回；建议随 PR 合并
- 小 tile reduction kernel 退化补充数据（git54e365d 构建时采集，仅作历史参考）：nanogpt LN 融合 x=64/r=768，bare-triton 全 tile 扫描最优 ~105us（对照 CANN eager LayerNormV3 11.65us）——git14dc54e 上 LN kernel 已达 3.6us，该项已随构建缺陷关闭
- fx graph cache 序列化失败（非阻塞警告）：`codecache.py _save_graph pickle.dumps` 报 `Can't get local object 'NPUCachingAutotuner._make_fast_run.<locals>.fast_run'`，仅导致 fx graph cache 无法持久化（每次冷启动重编译），不影响正确性与运行期性能；如后续版本方便可顺手修
