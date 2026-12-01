#!/bin/bash
# npu-shadow-env-sync: shadow 部署后 smoke 校验
# 用法: 在容器/目标机内, PYTHONPATH 已指向 shadow, bash smoke_check.sh <PYTHON> [KNOB1 KNOB2...]
# 输出 SMOKE_OK 才算部署成功; 任何失败项会打印具体错误
PY="${1:-/root/miniconda3/envs/z00803321_npu214/bin/python}"
shift
KNOBS="$@"
export TORCHINDUCTOR_COMPILE_THREADS=1

$PY - <<SMOKE
import sys
knobs = "$KNOBS".split()
fail = []
import torch, torch_npu
import torch_npu._inductor.triton_experimental.config as ncfg
# ① knob 可赋值（注册检查）
for k in knobs:
    if not k: continue
    try:
        setattr(ncfg, k, True if 'enable' in k or 'fusion' in k else 6)
    except AttributeError as e:
        fail.append(f'knob {k} 未注册(检查是否在 install_config_module 之前声明): {e}')
# ② overlay 完整性
try:
    from torch_npu._inductor.triton_experimental import npu_triton_heuristics
    from torch_npu._inductor.triton_experimental import npu_triton_helpers
except Exception as e:
    fail.append(f'overlay import 失败: {e}')
# ③ 最小编译
try:
    x = torch.randn(64, 768, device='npu', dtype=torch.float16)
    def g(a): return (a.float()*a.float()).mean(-1).sqrt()
    cc = torch.compile(g, options={'npu_backend': 'triton_experimental'})
    r = cc(x)
    torch.npu.synchronize()
except Exception as e:
    fail.append(f'compile 失败: {str(e)[:120]}')

if fail:
    print('SMOKE_FAIL')
    for f in fail: print(' -', f[:160])
else:
    print('SMOKE_OK')
SMOKE
