---
name: npu-compiler-pr-verify
description: >-
  NPU 编译器（torch_npu/_inductor triton_experimental）修复 PR 的双平台验证流水：
  部署→smoke→正确性→kernel census→对照基线→内网 bot 意见逐条处置（采纳+证据/
  驳回+证据）→PR 更新。含 pattern_matcher 签名契约核查法、FileCheck 断言解析、
  census 脚本模板。背景：!50227/!50364/!50409 三个 PR 的完整验证均走此流程，
  bot 一次驳回 3 条意见（2 采纳修复+1 条带签名证据驳回）全部命中。
  当用户提交/修订 NPU 编译器 PR、收到 bot 评审意见、或需要双平台（A2/A5）
  验证编译器修复时使用。
  Use when verifying NPU compiler fix PRs on A2/A5 platforms, handling
  gitcode bot review comments with evidence, or running kernel-level
  before/after benchmarks for compiler fixes.
---

# npu-compiler-pr-verify：编译器 PR 双平台验证流水

## 流程总览（6 步，按序不跳步）

```
部署 → smoke → 正确性 → census/性能 → bot 逐条处置 → PR 更新
```

每步有明确判据，不达判据不进下一步。

## 第 1 步：部署（shadow overlay 两步法）

用 npu-shadow-env-sync skill 的 rebuild_shadow.sh。**部署后必跑 smoke_check**，
不跑 smoke 的部署等于没部署。

## 第 2 步：正确性（cos/allclose vs eager）

```python
# 标准 A/B: 修复分支 compile vs eager 逐位/逐 cos 对照
cc = torch.compile(f, options={'npu_backend': 'triton_experimental'}, dynamic=False)
ref = f(*args)
r = cc(*args)
c = torch.nn.functional.cosine_similarity(r.float().flatten(), ref.float().flatten(), dim=0)
mx = (r.float()-ref.float()).abs().max()
# 判据: cos >= 0.9999999(或问题单规定的 atol) 且 max_abs 在 dtype 噪声内
```

## 第 3 步：kernel census（修复前后对照）

```python
with profile(activities=[CPU, NPU]) as prof:
    for _ in range(10): cc(*args)
    torch.npu.synchronize()
# 提取: ①目标核是否存在/消失 ②各核 per-call 时间 ③总 device time
# 关键对比项: 修复目标核的单次耗时 + 归约族/家族总占比
```

判据模板（对照问题单基线）：
- 目标核 per-call ≤ 3× GPU 同位（内网验收线）
- 总 wall 或归约族占比达问题单目标
- cos 与修复前一致（逐位或问题单容差）

## 第 4 步：双平台（A5 + A2）

| 平台 | 预期 | 验证点 |
|---|---|---|
| A5（病主）| 修复生效 | 修复目标核性能 + 正确性 |
| A2（无病）| **零伤害** | is_a5 门控分支不触发；同形状与修复前持平 |

A2 零伤害的判据：同形状 compiled/eager ratio 与修复前一致（±5%）。

## 第 5 步：bot 评审逐条处置（证据驱动）

模式（实测三轮全命中）：

```
对每条 bot 意见:
1. 读源码核实（找到 bot 引用的调用点/签名，本地验证）
2. 三选一: 采纳(改代码) / 驳回(给反证) / 部分采纳
3. 驳回必须附: 符号/源码行号级别的证据（如 _users 是 keyword-only 的签名）
4. 全部处置后在 PR 评论逐条回复(含复测数据)
```

**经典坑（本轮实踩）**：
- `CallFunction(fns, *args, _users=1, **kwargs)`: _users 是 keyword-only，
  位置参数永远是 op 的 args —— bot 常误判
- extra_check 是 `entry.extra_check(match)` 单参调用；handler 是
  `(match, *match.args, **match.kwargs)` —— 签名必须与捕获项逐一对应
- pre-grad 图的 target 是 **built-in**（torch.addmm / torch._C._nn.gelu），
  不是 torch.ops.aten.* —— pattern match 集合要覆盖 built-in 形式

## 第 6 步：PR 更新与口径

- commit message 含根因 + 修复 + 验证数据
- PR 正文含：现象→根因→修复→数据→与既有工作的关系
- 口径纪律：compile 倍数仅作放大倍数；基线标注批次(eval/train)；
  负结果透明入档

## 常见验证坑（本轮实踩）

| 坑 | 症状 | 对策 |
|---|---|---|
| post-grad pass 太晚 | gelu 已被 decomposition 拆散，pattern 不存在 | 改 pre_grad_custom_pass |
| knob 声明在 install_config_module 后 | 赋值 AttributeError | 声明移到 install 前 |
| shadow 与分支不同步 | "之前能跑现在不能跑" | 部署走 npu-shadow-env-sync |
| 缓存残留 | 改了 pass 但产物没变 | 删 TORCHINDUCTOR_CACHE_DIR + __pycache__ |
| FileCheck 断言 | 生成码 grep 不中 | 用 TORCH_COMPILE_DEBUG dump 真实产物 |
| VPN 断连 | SSH 超时 | 走 A2 跳板或等恢复；大输出走文件桥接 |
