# 上报提交包索引

> 生成：2026-11-05 20:08 | 共 9 项

| # | 内容 | 类型 | 靶向 | 材料 | 状态 |
|---|------|------|------|------|------|
| 1 | torch_npu git54e365d 构建缺陷（≥3层精度 + LN 10x 回退） | bug report | torch_npu 社区/内部渠道 | docs/上报材料_triton_ascend_四问题_20261102.md 问题一/二 + 交叉验证表 | 材料齐（git14dc54e 已修复，报缺陷供构建侧回溯） |
| 2 | select_algorithm **kwargs 一行修复（torch 2.14 签名跟进） | code PR | torch_npu | 远端 select_algorithm.py 补丁（备份 .bak_20261031）+ diff | 已验证可用，待提 PR |
| 3 | CANN runtime npu._C 提交 96-134μs/op 性能报告 | perf issue | CANN | evidence/p0_host_path_verdict.json + p0_llamasmall_verdict.json（逐层分解） | 数据齐 |
| 4 | triton-ascend reduction kernel 退化（9.1.0 6.7μs → 9.2.0 70μs，交叉 3.6μs） | perf issue | triton-ascend | 上报材料 问题一 + bare-triton 对拍 + tile 扫描 | 随构建缺陷关闭，改报为历史归因 |
| 5 | triton-ascend fp16 GEMM tiling 1.16×（fp32 反超 1.42× 证明空间） | perf issue | triton-ascend | align_v4 llama16h 双 dtype 对照 kernel_details.csv | 数据齐 |
| 6 | LLaVA layout 转换占 kernel 45%（来源算子统计） | perf issue + 数据 | triton-ascend + GPU agent | evidence/lst_layout_sources.json（L254/255/256 共 226 节点）+ lst_layout_debug/ 完整图 | 溯源完成 |
| 7 | triton-ascend GELU-tanh 融合 2.5×（fp32 tanh+pow 链实现差距） | perf issue | triton-ascend | 四路对比（in-graph 9.84 / bare-triton 51 / F.gelu 21.6 / eager 187us）+ tile 扫描 | 已定案 |
| 8 | torch_npu train 图重入缺陷（KV cache 切片写回触发） | bug report | torch_npu | 上报材料 问题四：H1-H4/G/TEST5 七重证据 + 最小复现 + workaround | 二分闭环 |
| 9 | fx_passes can_merge_dims 相邻轴守卫（issue #5209） | 已提 PR #47232 | triton-ascend | 等 review | 已提交 |

## 提交顺序建议

1. 问题四（train 重入）——最新发现，GPU 侧也关心（Meta llama 生态影响面大）
2. PR#2（select_algorithm 一行修）——最小成本
3. 问题一/二（构建缺陷）——已修复，作为构建侧回溯材料提交
4. perf issues #5/#7/#3（fp16 GEMM / GELU-tanh / CANN runtime）——同批算子实现差距证据
5. #6 layout——先与 GPU agent 对齐统计口径再定优化方向
6. #4 已随构建关闭，仅作历史归因附件