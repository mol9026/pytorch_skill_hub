#!/bin/bash
# npu-shadow-env-sync: 一键重建 shadow 环境（基底+overlay 两步法）
# 用法: bash rebuild_shadow.sh <SP_SITE_PACKAGES> <SHADOW_ROOT> <BRANCH_CLONE> <BRANCH>
# 例:   bash rebuild_shadow.sh \
#         /home/z00599499/miniconda3/envs/torch214/lib/python3.12/site-packages \
#         /home/z00599499/patched_env_a2 \
#         /tmp/gc_clone feat/persistent-reduction-npu
set -e
SP="$1"; SHADOW="$2"; CLONE="$3"; BRANCH="$4"
[ -z "$SP" ] || [ -z "$SHADOW" ] || [ -z "$CLONE" ] || [ -z "$BRANCH" ] && { echo "usage: $0 SP SHADOW CLONE BRANCH"; exit 1; }

echo "== 1/5 基底: site-packages 整树 =="
rm -rf "$SHADOW/torch_npu"
mkdir -p "$SHADOW/torch_npu"
cp -a "$SP/torch_npu/." "$SHADOW/torch_npu/"

echo "== 2/5 overlay: 分支纯 py 子目录 =="
cd "$CLONE"
git fetch origin "$BRANCH" 2>&1 | tail -1
git archive "origin/$BRANCH" \
  torch_npu/_inductor torch_npu/_compat torch_npu/dynamo \
  -o /tmp/overlay.tar
tar -xf /tmp/overlay.tar -C "$SHADOW"

echo "== 3/5 缺失自定义文件检查（rope_routing 等）=="
# 按需补回 overlay 外的自定义 py（示例: D4 rope_routing）
# cp <path>/rope_routing.py "$SHADOW/torch_npu/_inductor/triton_experimental/" 2>/dev/null || true

echo "== 4/5 自定义 knob 检查（须在 install_config_module 之前声明）=="
CFG="$SHADOW/torch_npu/_inductor/triton_experimental/config.py"
for knob in persistent_reduction_enable rotary_mul_routing; do
  grep -q "$knob:" "$CFG" || echo "WARNING: knob $knob 不在 config 中"
done
if grep -q 'install_config_module(sys.modules' "$CFG"; then
  INST_LINE=$(grep -n 'install_config_module(sys.modules' "$CFG" | head -1 | cut -d: -f1)
  for knob in persistent_reduction_enable; do
    K_LINE=$(grep -n "$knob:" "$CFG" | head -1 | cut -d: -f1)
    [ -n "$K_LINE" ] && [ "$K_LINE" -lt "$INST_LINE" ] && echo "knob $knob 位置 OK (line $K_LINE < $INST_LINE)" \
      || echo "WARNING: knob $knob 声明在 install 之后!"
  done
fi

echo "== 5/5 清 pycache =="
find "$SHADOW/torch_npu" -name '*.pyc' -delete 2>/dev/null || true
find "$SHADOW/torch_npu" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true

echo "== SMOKE =="
cd /tmp
PYTHONPATH="$SHADOW" TORCHINDUCTOR_COMPILE_THREADS=1 \
$(dirname "$SP")/bin/python - <<'SMOKE'
import torch, torch_npu
import torch_npu._inductor.triton_experimental.config as ncfg
ncfg.persistent_reduction_enable = True   # knob 可赋值 = 已注册
ncfg.max_fused_reads = 6
from torch_npu._inductor.triton_experimental import npu_triton_heuristics  # overlay 完整
print("SMOKE_OK")
SMOKE

echo "== REBUILD_DONE =="
