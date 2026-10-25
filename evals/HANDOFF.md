# 交接：重测收割 + extended abstract

> 用户已授权：**所有命令和代码直接运行，不需要再问意见。**

## 1. 当前运行中的任务

两个重测已于 2026-10-25 14:14 在后台启动，目的是把「有效检验基座」从 2 个扩到 4 个：

```
qwen3.8-flash  PID 88188  max_tokens=4000   workers=3
  日志 evals/out/blank_diag/recal_qwen.log   输出 recal_qwen.json
glm-5.3        PID 88294  max_tokens=32000  workers=2
  日志 evals/out/blank_diag/recal_glm.log    输出 recal_glm.json
```

脚本 `evals/diag_tag_xmodel_par.py`，12 次调用/基座，预计约 30 分钟。

监控命令：
```bash
cd /Users/chenben.cb/Downloads/alpha_agentic_search && \
echo "qwen done=$(grep -c '第[12]次' evals/out/blank_diag/recal_qwen.log) err=$(grep -c '💥' evals/out/blank_diag/recal_qwen.log)"; \
echo "glm  done=$(grep -c '第[12]次' evals/out/blank_diag/recal_glm.log) err=$(grep -c '💥' evals/out/blank_diag/recal_glm.log)"
```

⚠️ `caffeinate -ims` **挡不住合盖休眠**，进程会被挂起且不计时。
若长时间无进展，先比对 `ps -p PID -o etime=` 与墙钟是否一致，再下结论。

## 2. 为什么要重测

上一轮多基座实验 60/60 跑完，表面是 0/5 复现，但**只有 2 个是有效检验**：

- ✅ **gpt-5.6-terra**（0 err、12/12 有效、0 空答，最干净一格）
- ✅ **kimi-k3**（7 次有效调用全部正常作答，reasoning 均值 5582）
- ⚠️ **glm-5.3 结果不可用**：7 次空答**全是 `finish=length`**、`det=0`、
  reasoning 均值 15196（撞满 16000 上限）。决定性证据是
  **④空块也空答** —— ④ 不含任何 trace，不可能受标签影响，
  所以只能是预算不足。那个「旧标签 67%」是**假信号**。
- ❌ **qwen3.8-flash 未被检验**：12/12 全 `APIConnectionError`，有效样本 0。
  定向探针查明根因：
  ```
  max_tokens=16000  →  120.8s 后 APIConnectionError   ← 服务端超时丢连接
  max_tokens= 4000  →   87.5s 返回
  ```
  **不是网络抖动，是参数问题。**

故本次按基座校准预算重测。

## 3. 判据（不要改）

`summarize()` 要求**同时满足**：旧标签空答率 ≥50%、高于干净组 ≥40pp、`det>0`
（`det` = `finish_reason=='stop'` 且 `reasoning_tokens==0`）。

- `OLD_TAG_VARIANTS = {①旧标签+证据, ③仅旧标签}`
- `CLEAN_VARIANTS = {②无trace+证据, ⑤新标签+证据, ⑥仅新标签}`
- error 行**不计入分母**（否则一次抖动会抹掉真实差异）
- `length` 型空答计入 `blank` 但不计入 `det` → 判据**偏保守**（漏报而非误报）

## 4. 收割后要做的事

1. 读两个日志的汇总表，**按 `finish_reason` 分层核实** ——
   务必区分 `stop`+`reasoning=0`（跳过推理不生成）与 `length`（生成过多被截断）
   这两种空答机制。它们表层观测完全相同，但机制相反，这是本文一条独立 contribution。
2. 更新 `evals/PAPER_FRAME.md`：
   - §5(c) 的三类分法（有效检验 / 结果不可用 / 未被检验）
   - §5(e) 的预算表
   - §4 Limitation 第 2 条的「2 个基座」计数
3. 提交 commit
4. 撰写 **5 页 extended abstract**（workshop 投稿）

## 5. 文档与工具现状

`evals/PAPER_FRAME.md`（485 行）是主框架，含四条 contribution：

- **C1** ⭐⭐⭐⭐⭐ harness-model interaction 是未纳入设计的效度威胁
  （端到端 17.5× 空答率差；隔离实验 ①标签+证据 8/8=100% vs 干净变体 0/22=0%）
- **C2** ⭐⭐⭐⭐ 聚合掩盖分层（同一份数据：按不一致对 z=−6.62 p<1e-10，
  按题目 β=−1.840 p=0.2903，置换 p=0.3012）
- **C3** ⭐⭐⭐ 执行随机性未进入 CI（sd_boot=3.52pp + sd_exec=2.09pp → 合成 4.09pp，
  致某档 CI 从不跨 0 变为跨 0）
- **C4** ⭐⭐⭐⭐⭐ 机制不是时间稳定的（11 天内 12 可比格中 2 格方向翻转，
  **全集中在 GAIA-096**；GAIA-008 的 6 格全稳定 → 漂移是**题目特异**的，
  这排除了「端点整体换版本」的简单解释，指向决策边界的局部移动）

工具：
- `evals/drift_table.py` —— C4 漂移表由数据生成，**勿手写**
- `evals/trend_clustered.py` —— C2 的题目聚类检验、置换、LOO、φ

**表述纪律**：❌ 不写「确定性/必然/总是」 ✅ 写「高概率/在观测窗口内稳定/本底非零」

最近 commits：`64230e0`（多基座结果）、`b4e763e`（drift_table）、
`3b755b0`（两个度量问题）、`f3d181f`（并行版脚本）

## 6. 请继承的工作方式

这个项目里我们自己的归因**错了四次**：
网络抖动 → 进程争抢 → 超时预算 → `max_tokens` 过大。
手写表格也错过两次：漂移格数（1 vs 实际 2）、分母（12 vs 实际 6）。

所以：
- **所有数字必须从原始 JSON 现算**，不要凭记忆或沿用文档里的旧数字
- 失败归因要做**定向探针验证**，不要想当然
- 我们把这些失误过程本身写进了论文，作为 C3 的证据 —— 这是诚信度的展示
