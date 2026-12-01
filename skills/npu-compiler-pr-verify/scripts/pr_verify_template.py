#!/usr/bin/env python3
"""npa-compiler-pr-verify: census + correctness A/B 模板
用法: 修改 MODEL/FN 后在目标机跑; 输出 JSON 结果(基线/修复/对照)
"""
import os, json, torch, torch_npu
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
import torch_npu._inductor.triton_experimental.config as ncfg
# 按需打开 knob
# ncfg.persistent_reduction_enable = True
torch.manual_seed(0)
from torch.profiler import profile, ProfilerActivity

def prof_us(fn, iters=10):
    fn(); torch.npu.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
    total = 0.0
    per = {}
    for evt in prof.events():
        if evt.self_device_time_total:
            total += evt.self_device_time_total / iters
            key = evt.name[:44]
            per[key] = per.get(key, 0) + evt.self_device_time_total / iters
    return round(total, 1), sorted(per.items(), key=lambda x: -x[1])[:5]

# === 在此定义被测表达式和输入 ===
def make_args():
    ...

def target_fn(*args):
    ...

def eager_fn(*args):
    ...
# === END ===

results = {}
args = make_args()
# 正确性
cc = torch.compile(target_fn, options={'npu_backend': 'triton_experimental'}, dynamic=False)
r = cc(*args)
ref = eager_fn(*args)
if hasattr(r, 'flatten'):
    c = torch.nn.functional.cosine_similarity(r.float().flatten(), ref.float().flatten(), dim=0).item()
    mx = (r.float()-ref.float()).abs().max().item()
    results['correctness'] = {'cos': round(c, 6), 'max_abs': round(mx, 5)}
# census
t, top = prof_us(lambda: cc(*args))
results['compiled'] = {'total_us': t, 'top': top}
te, tope = prof_us(lambda: eager_fn(*args))
results['eager'] = {'total_us': te, 'top': tope}
results['ratio_vs_eager'] = round(t/max(te, 0.1), 2)

json.dump(results, open(os.environ.get('OUT_JSON', '/tmp/pr_verify.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in results.items() if k != 'compiled'}, indent=1))
print('VERIFY_DONE')
