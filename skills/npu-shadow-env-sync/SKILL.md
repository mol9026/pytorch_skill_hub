---
name: npu-shadow-env-sync
description: >-
  NPU shadow 环境（PYTHONPATH overlay）的正确部署/重建/换分支流程：site-packages
  基底 + 分支纯 py 目录 overlay 两步法，knob 必须声明在 install_config_module 之前，
  每次部署后跑 smoke 校验。背景：2026-11-26~28 一轮验证中 7 次翻车全是同一根因
  变体（单文件补丁/跨版本目录拼接/部分 tar 提取 = Frankenstein 拼接态），含 5 个
  合入阻断级 bug 被"环境状态漂移"掩盖。
  当用户要求部署分支到 shadow 环境、重建 shadow、切换 overlay 分支、或 shadow
  环境出现"之前能跑现在不能跑"时使用。
  Use when deploying branch code to a PYTHONPATH shadow env, rebuilding an NPU
  test environment, switching overlay branches, or diagnosing shadow env
  regressions where "it worked before" but fails now.
---

# npu-shadow-env-sync：shadow 环境部署铁律与重建流程

## 核心铁律（7 次翻车的教训浓缩）

1. **基底 + overlay 两步走，禁止单文件补丁**——单文件补丁会把不同版本的文件
   拼在一起（"D4 config × P3 codegen × 更老 helpers"），每个文件单看差不多对，
   组合必炸。
2. **py 归 overlay，binary 归基底**——只 overlay 纯 py 目录（torch_npu 的
   `_inductor`、`_compat`、`dynamo` 等）；`_C.so`/`lib/`/`csrc`/`_init` 必须留在
   site-packages 基底（二进制耦合）。
3. **config knob 必须声明在 `install_config_module(sys.modules[__name__])`
   之前**——install 之后模块命名空间被替换、`__setattr__` 变严格，post-install
   声明的 knob 赋值直接 AttributeError。
4. **每次部署后必须跑 smoke**（import + 关键 knob 赋值 + heuristics import），
   不跑 smoke 的部署等于没部署。

## 标准重建流程（A2/A5 通用，5 步）

```bash
#!/bin/bash
set -e
SP=<env>/lib/python3.1x/site-packages
SHADOW=/home/<user>/patched_env  # PYTHONPATH 指向的 shadow 根
BRANCH_COMMIT=<目标分支 commit>

# 1) 基底：从 site-packages 整树拷贝（py/bin 天然一致）
rm -rf $SHADOW/torch_npu
mkdir -p $SHADOW/torch_npu
cp -a $SP/torch_npu/. $SHADOW/torch_npu/

# 2) overlay：从分支提取纯 py 子目录（git archive 保路径）
cd <branch_clone>
git fetch origin <branch> && git archive FETCH_HEAD \
  torch_npu/_inductor torch_npu/_compat torch_npu/dynamo \
  -o /tmp/overlay.tar
tar -xf /tmp/overlay.tar -C $SHADOW

# 3) 若 overlay 覆盖了 utils/ 等，确认没有破坏 binary 耦合文件；
#    缺失的自定义文件（如 rope_routing.py）单独补回

# 4) 自定义 knob 追加（必须在 install_config_module 之前的声明区）
#    例：config.py 尾部 install 行之前插入：
#    rotary_mul_routing: str = "off"

# 5) 清 pycache + smoke
find $SHADOW/torch_npu -name '*.pyc' -delete
find $SHADOW/torch_npu -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
```

## Smoke 校验（部署后必跑，3 项）

```python
import torch, torch_npu
import torch_npu._inductor.triton_experimental.config as ncfg
# ① 关键 knob 可赋值（验证 knob 在 install 前声明）
ncfg.persistent_reduction_enable = True
ncfg.max_fused_reads = 6
# ② heuristics/lowering 模块 import（验证 overlay 文件齐全）
from torch_npu._inductor.triton_experimental import npu_triton_heuristics
# ③ 编译级最小验证（一个 mm/small model compile 通过）
# 输出 SMOKE_OK 才算部署成功
```

## 翻车案例速查（为什么必须这样）

| 翻车 | 根因 | 铁律条目 |
|---|---|---|
| shadow config 缺 persistent knob → knob 赋值崩 | D4 同步只换了 config 单文件 | 1 |
| config 版本比 codegen 老 → nonnegative_clamp_mode 缺失 | 9 文件只同步部分 | 1 |
| helpers.py 缺 `le` → persistent 路径崩 | 旧 helpers + 新 codegen 拼接 | 1 |
| `_compat/inductor.py` 缺 `pop_compiled_triton_kernel_loader` | _compat 没跟着 overlay | 1/2 |
| 缺 `launcher_codegen` 模块 | overlay 目录不全 | 2 |
| P3 分支 config knob 声明在 install 后 → knob 永不存在 | 分支自身 bug | 3 |
| utils overlay 破坏 binary 耦合 → npu_custom_dist 不存在 | utils 留在基底 | 2 |

## 已知坑

- **knob-after-install**：`install_config_module` 之后模块 `__setattr__` 严格化，
  新 attr 赋值直接 AttributeError（曾让 PR !50364 "合入即炸"，b6f399438 修复）。
  新 knob 一律写进 config.py 的 typed-default 区（install 行之前）。
- **utils/ 的归属**：site-packages 的 utils 与 binary 耦合深（npu_custom_dist
  等注册），P3 分支的 utils 反而更老——**utils 永远留基底**。
- **docker cp 的宿主路径**：SFTP 上传默认落在宿主 /root，docker cp 源路径要对。
- **/tmp 是容器内路径**：宿主 SFTP 看不见，桥接要走 /mnt 或 /home 等挂载目录。

## 关联

- recipe 实例：A5 `evidence/shadow_recipe_20261126.txt`（base/overlay/extras 全记录）
- 翻车全记录：archaeology/NOTES §35-36（A5 七轮）、§55（A2 归因）
- 相关 skill：npu-env-gate（环境验收门禁，本 skill 的下游）
