# 重建的注入读数（不可再生，故纳入版本管理）

`evals/out/` 在 .gitignore 内，实验产物本不入库。但这三个 sidecar
是**从日志重建**的，不是仪器原始输出，重跑也无法再生 —— 原始计数
只存在于 `evals/out/fault_injection/p0_stage_run.log` 的 `[fault]` 块里，
而该日志同样不入库。故在此备份一份。

## 事故经过

`--out` 指向同一文件、232 行全部完成时，`run_multihop_eval.py` 会
resume 后一题不跑，却照样写 sidecar，把真实跑次的 `by_arm` /
`hits_by_stage` 覆盖成 `0/0 次调用`；`tee` 同时截断了逐档日志。

逐行结果里的 `llm` 字段只有**总调用数**，没有 stage 归属、也没有
"中没中招"，所以 sidecar 一旦覆盖就永久丢失实测注入率 ——
而报告必须用实测 p 而非设定 p 去对 `1-(1-p)^k`。

已在 `c37ce5a` 修复：本轮 `calls_total < 0.5×行数` 且旧 sidecar 调用
更多时，判定为无操作续跑，保留旧读数，本轮另存 `.noop.json`。

## 重建后的值（stage-matched，FAULT_STAGES=summary）

| 档 | 设定p | 实测p | k_bl | k_al | BL中招 | AL中招 |
|---|---|---|---|---|---|---|
| p001 | 0.01 | 0.43% | 1.00 | 1.00 | 0/116 | 1/116 |
| p002 | 0.02 | 2.16% | 1.00 | 1.00 | 3/116 | 2/116 |
| p005 | 0.05 | 6.90% | 1.00 | 1.00 | 7/116 | 9/116 |

`k_bl = k_al = 1.00` 证明 stage-matched 设计按预期生效，预测Δ ≡ 0。

每个文件内都写了 `_recovered_from` 字段标明来源。
