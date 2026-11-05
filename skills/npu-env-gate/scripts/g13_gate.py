#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''g13 环境组合验收门禁（一键版）。
用法：python g13_gate.py [--json OUT.json]
检查项：环境自报 / g12(1层) / g13(3层+16层) / LN kernel 计时 / 清缓存编译
exit code: 0=全过, 1=有失败项
前置：NPU 服务器 + torch_npu + transformers + precision_watchdog.py 同目录（g12 可选）'''
import os
import sys

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import shutil
import json
import time

import torch
import torch_npu  # noqa: F401

RESULTS = {"date": time.strftime("%Y-%m-%d %H:%M")}
FAILED = []

print("== 0. 清缓存 ==")
shutil.rmtree("/tmp/torchinductor_" + os.environ.get("USER", ""), ignore_errors=True)
shutil.rmtree(os.path.expanduser("~/.triton/cache"), ignore_errors=True)

print("== 1. 环境自报 ==")
RESULTS["stack"] = {"torch": torch.__version__, "torch_npu": torch.__version__}
print(torch.__version__, torch_npu.__version__)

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
    del c, m
    torch.npu.empty_cache()
    return round(cos, 6)


print("== 2. g12 (1层) ==")
RESULTS["g12_1L"] = gate(1)
print(f"1L cos={RESULTS['g12_1L']} {'PASS' if RESULTS['g12_1L'] > 0.999 else 'FAIL'}")
if RESULTS["g12_1L"] <= 0.999:
    FAILED.append("g12_1L")

print("== 3. g13 (3层+16层) ==")
RESULTS["g13_3L"] = gate(3)
print(f"3L cos={RESULTS['g13_3L']} {'PASS' if RESULTS['g13_3L'] > 0.999 else 'FAIL'}")
if RESULTS["g13_3L"] <= 0.999:
    FAILED.append("g13_3L")
RESULTS["g13_16L"] = gate(16, 512)
print(f"16L cos={RESULTS['g13_16L']} {'PASS' if RESULTS['g13_16L'] > 0.999 else 'FAIL'}")
if RESULTS["g13_16L"] <= 0.999:
    FAILED.append("g13_16L")

print("== 4. LN 融合 kernel 计时 ==")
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
RESULTS["ln_kernel_us"] = round(tot / 50, 1)
print(f"LN kernel: {RESULTS['ln_kernel_us']} us/call "
      f"{'PASS' if RESULTS['ln_kernel_us'] < 15 else 'FAIL'} (<15)")
if RESULTS["ln_kernel_us"] >= 15:
    FAILED.append("ln_kernel")

print("== 5. 清缓存编译冒烟（select_algorithm 签名检查）==")
shutil.rmtree("/tmp/torchinductor_" + os.environ.get("USER", ""), ignore_errors=True)
mm_a = torch.randn(128, 128, device="npu", dtype=torch.float16)
mm_b = torch.randn(128, 128, device="npu", dtype=torch.float16)
try:
    (mm_a @ mm_b).sum().item()
    print("mm compile: PASS")
except Exception as e:
    print("mm compile: FAIL", str(e)[:120])
    FAILED.append("select_algorithm_signature")

RESULTS["failed"] = FAILED
json.dump(RESULTS, open("g13_result.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(RESULTS, ensure_ascii=False, indent=1))
sys.exit(0 if not FAILED else 1)
