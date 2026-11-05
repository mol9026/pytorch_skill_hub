---
name: npu-env-gate
description: >-
  NPU 环境/版本组合验收门禁（g13 标准）：换 CANN、换 torch_npu 构建、重装服务器、
  或新搭环境后，3 分钟内判定该组合是否可采数据。包含 ≥3 层单图精度缺陷、
  reduction 融合 kernel 退化、select_algorithm 签名漂移三个已实证的"静默劣化"
  检查项——g12（1 层 gate）无法暴露它们。背景：2026-10/11 一次环境重建中，
  git54e365d 构建的缺陷被 g12 漏检 3 天，污染了全部性能数据。
  当用户报告换版本后精度/性能异常、新环境验收、或 CANN/torch_npu/triton-ascend
  版本组合选型时使用。
  Use when validating NPU env/version combos after reinstall or upgrade,
  choosing CANN/torch_npu/triton-ascend versions, or diagnosing silent
  perf/precision degradation that g12 single-layer gate misses.
---

# npu-env-gate：NPU 环境组合验收门禁（g13 标准）

## 为什么 g12 不够

g12 只测 1 层模型。以下三个缺陷**只在多层/特定 kernel 路径上暴露**，
1 层 gate 全部漏检（2026-10/11 实证，污染 3 天数据）：

| 缺陷 | g12 表现 | g13 检查项 | 触发条件 |
|------|---------|-----------|---------|
| ≥3 层单图精度缺陷（cos 0.82~0.63） | PASS（1层 cos 0.999999） | 3 层整图 cos | ≥3 层融进单个 inductor 图 |
| reduction 融合 kernel 退化（10x） | 不测 kernel | LN 融合 kernel 计时 | x 小 r 大的 LN/RMSNorm 融合 |
| select_algorithm 签名漂移（tuned_mm 崩） | 不触发 | 清缓存后 mm 路径编译 | 清 inductor 缓存 + multi-template |

## g13 门禁（3 分钟）

换 CANN / 换 torch_npu 构建 / 重装服务器后，依次跑以下 4 项，**全过才可采数据**：

```bash
# 前置：清缓存（保证测的是新组合的真实行为）
rm -rf /tmp/torchinductor_$USER ~/.triton/cache

# 1. 环境自报
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())"
# 期望: NPU True；记录两个版本号

# 2. g12（1 层，原有回归门）
python precision_watchdog.py --gate g12 --json g12.json
# 期望: PASS

# 3. g13（3 层 + 16 层，本次新增）
python - <<'EOF'
import torch, torch_npu
from transformers import LlamaConfig, AutoModelForCausalLM
def gate(n, seq=128):
    torch.manual_seed(42)
    cfg = LlamaConfig(num_hidden_layers=n)
    m = AutoModelForCausalLM.from_config(cfg).to("npu", torch.float16).eval()
    m.config.use_cache = False
    torch.manual_seed(123)
    ids = torch.randint(0, cfg.vocab_size, (1, seq), device="npu")
    attn = torch.ones_like(ids)
    with torch.no_grad():
        ref = m(input_ids=ids, attention_mask=attn).logits
    c = torch.compile(m, options={"npu_backend": "triton_experimental"})
    with torch.no_grad():
        out = c(input_ids=ids, attention_mask=attn).logits
    torch.npu.synchronize()
    cos = torch.nn.functional.cosine_similarity(
        ref.flatten().float().unsqueeze(0), out.flatten().float().unsqueeze(0)).item()
    print(f"{n}L: cos={cos:.6f} {'PASS' if cos > 0.999 else 'FAIL'}")
gate(3); gate(16, 512)
EOF
# 期望: 3L 和 16L 均 PASS（>0.999）

# 4. LN 融合 kernel 计时
python - <<'EOF'
import os
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch, torch_npu
a = torch.randn(64, 768, device="npu", dtype=torch.float16)
w = torch.randn(768, device="npu", dtype=torch.float16)
def f(a, w):
    s = a + 1.0
    s32 = s.float()
    var = s32.pow(2).mean(-1, keepdim=True)
    return (s32 * torch.rsqrt(var + 1e-5)).to(a.dtype) * w
cf = torch.compile(f, options={"npu_backend": "triton_experimental"})
with torch.no_grad():
    cf(a, w)
torch.npu.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
    for _ in range(50):
        with torch.no_grad():
            cf(a, w)
    torch.npu.synchronize()
tot = sum(e.device_time_total for e in prof.key_averages()
          if e.device_time_total > 0 and "triton" in e.key.lower())
print(f"LN kernel: {tot/50:.1f} us/call")
EOF
# 期望: < 15 us（健康值 3.6-6.7us；>=50us 即 reduction 融合退化）
```

## 版本组合快速判断表（2026-11 实证）

| CANN | torch_npu 构建 | 3 层精度 | LN kernel | 判定 |
|------|---------------|---------|-----------|------|
| 9.1.0 | git1b64dad（自编译） | PASS | 6.7us | 可用（旧基线）|
| 9.2.0 正式 | **git54e365d（自编译）** | **FAIL 0.82** | 70us | **禁用** |
| 9.2.0-beta.2 | git14dc54e（自编译） | PASS | 3.6us | 可用 |
| 9.2.0 正式 | **git14dc54e**（自编译） | PASS | **4.8us** | **推荐**（当前生产）|
| 9.2.0 正式 | 2.16.0+git111ec0d | PASS（eval） | — | 可用（容器验证）|

规律：**同 triton-ascend 3.6.0 下，病灶在 git54e365d 构建本身**；换构建即愈，
CANN 9.1.0/9.2.0-beta.2/9.2.0 正式版均无罪。

## 常见坑（本次踩过的）

1. **自编译 wheel 无背书**：`pip show torch_npu` 的 `direct_url.json` 若指向
   `file:///root/...`（本地打包），该构建未经官方验证——新环境优先用官方 wheel，
   或从已验证的机器/容器提取（venv 打包 tar 而非找 whl）。
2. **异版本 CANN 的 lib 路径**：`libhccl.so`/`liberror_manager.so` 在
   `$CANN/aarch64-linux/lib64`（不是 runtime/lib64）；容器内 npu-smi 可能是
   0 字节空壳，需 `docker cp` 真二进制。
3. **缓存掩盖**：换 wheel 后必须清 `/tmp/torchinductor_*` 与 `~/.triton/cache`，
   否则 fx cache 命中旧编译产物，测的不是新组合。
4. **"清缓存后崩" ≠ 新 bug**：`LoweringException: TypeError ... best_config_future`
   是 torch_npu `select_algorithm.py` 签名漂移（缺 `**kwargs`），一行修复，
   修前表现为"只有清缓存才崩"。

## 相关 skill

- `npu-precision-toolkit`：g12 watchdog 四件套（g13 通过后的深度排查工具）
- `red-green-validation`：缺陷归因的红绿实验协议（本次三轮交叉验证即按此执行）
