# 交接 2：文献搜索 + 核心点复盘 + 论文写作

> 用户已授权：**所有命令和代码直接运行，不需要再问意见。**

## 0. 当前运行中的任务

```
GAIA-095 补跑   PID 7865
  目的：把 C4 可比格子从 12 扩到 18
  命令：diag_tag_xmodel_par.py --models claude-opus-5 --cids GAIA-095
        --reps 4 --workers 2 --max-tokens 16000 --out tag_gaia095_backfill.json
  日志：evals/out/blank_diag/gaia095_backfill.log
  24 次调用，约 20 分钟
```

早期信号（已观察到）：①旧标签+证据 **4/4 空答，finish=stop、reasoning=0tok** ——
与 GAIA-008 的确定性签名一致。

监控：
```bash
cd /Users/chenben.cb/Downloads/alpha_agentic_search && \
grep -c "第[1-4]次" evals/out/blank_diag/gaia095_backfill.log; \
grep -v "Warning\|pkg_resources\|^  import" evals/out/blank_diag/gaia095_backfill.log | tail -8
```

⚠️ `caffeinate -ims` 挡不住合盖休眠。若无进展先比对 `ps -p 7865 -o etime=` 与墙钟。
⚠️ **不要并发启动第二个跑批进程** —— 这是本项目反复踩到的坑（网关配额争抢会伪装成 `APIConnectionError`）。

### 收割后要做的

1. 从 JSON 现算 GAIA-095 的 6 个变体，与 `diag_report.json`（10-14）同格对比
2. 把 `drift_table.py` 的 `EPOCH_NEW` 扩展为同时读 `tag_cross_model.json`
   与 `tag_gaia095_backfill.json`，重新生成 18 格漂移表
3. 更新 `PAPER_FRAME.md` 的 C4 与 §5(b)
4. 提交

**预期**：10-14 时 GAIA-095 ①③ 均 2/2=100%、②为 1/2=50%。
若 ① 仍 100% 而 ③ 翻转，则"漂移是题目特异的"结论进一步加强。

---

## 1. 已完成的实验（全部已从原始数据重跑核验，2026-10-25 下午）

| 贡献 | 核验方式 | 数字 |
|---|---|---|
| **C1** 端到端 | `out/multimodel/gaia_claude-opus-5_x2.json` | 53/232=**22.84%** vs **3/230**=**1.30%**，G=116。精确倍数 **17.5144×** —— ⚠️ 本行此前的「应改为 17.7×」是**错的**（第 6 次误归因）：17.7 来自 53/3，假定两臂同分母；实际 baseline 臂有 1 行 err 被剔除，分母是 230 而非 232。`verify_blank_asymmetry.py` 实测 ratio=17.5144。**论文写 17.5×。** |
| **C1** 隔离实验 | `out/blank_diag/tag_cross_model.json` | ①旧标签+证据 **8/8=100%**、③仅旧标签 4/8=50%、干净组 **0/22=0%**、det **12/12** |
| **C2** 聚合翻转 | `evals/trend_clustered.py` | β=**−1.840** se=1.732 p=**0.2903**；置换 p=0.3012；L3 单层 p=0.1071 CI=[−10.83,+1.17]；原 Cochran-Armitage z=−6.62 p<1e-10 |
| **C3** 执行 SD | `evals/analyze_noise_floor.py --data out/noise_floor/gaia_noisefloor_gpt-5-6-terra_x5.json` | 逐轮净差计数 [+5,+1,−1,+3,+4]，SD=2.41（**计数单位**）→ 换算 **2.09pp**；sd_boot=3.52pp → sd_tot=**4.10pp**（文档 4.09pp 为舍入差） |
| **C4** 时间漂移 | `evals/drift_table.py` | 12 可比格中 **2 格方向翻转**，全在 GAIA-096；GAIA-008 的 6 格全稳定 → **漂移是题目特异的** |

### 跨基座实验（60/60 完成）

**0/5 复现，但必须分三类读**：
- ✅ **有效检验（2 个）**：gpt-5.6-terra（0 err、12/12 有效、0 空答）、kimi-k3（7 次有效全作答）
- ⚠️ **结果不可用（2 个）**：glm-5.3（7 次空答全是 `finish=length`、det=0）、deepseek-v4-pro（6/12 err）
- ❌ **无有效样本（1 个）**：qwen3.8-flash

**措辞纪律（必须遵守）**：
- ✅ 可写「在 2 个基座上**有效检验**，均未触发」
- ❌ 不可写「在 5 个基座上检验均未触发」

### §5(f) `max_tokens` 两头堵（已二次独立验证）

```
qwen3.8-flash  @4000   err 0/12，但 12/12 全部 finish=length、rt 顶满 4000
               @8000   120.9s APIConnectionError
               @12000  120.8s APIConnectionError
               @16000  121.0s APIConnectionError
               @24000  120.9s APIConnectionError
```
两轮独立重跑逐格一致（`recal_qwen.json` / `recal_qwen_v2.json`），
`reasoning_chars` 均值约 14.8k 而正文为空 —— **模型确实在生成**，只是预算被推理耗尽。

**反网络解释的关键**：4000 那轮 err=0/12，12 次请求全部成功返回且字段完整。
网络故障只产生 error，**不可能产生「成功返回且字段完整的截断响应」**。

结论：**预算太小必截断、太大必超时**；对 glm 窗口窄到 16000~32000，对 qwen **为空集**。
在这类基座上「空答率」这个指标**无法被测量** —— 不是模型不行，是度量工具失效。

---

## 2. 本次任务：文献搜索 + 复盘

### 2.1 加载 skills

已安装（`~/.codeflicker/skills/`）：
- **`ai-topconf-idea`** —— 用于复盘核心点是否够顶会分量
- **`ai-top-paper-writing`** —— 用于写作
- `paper-reference-checker` —— 查文献真伪

用 `use_skill` 加载前两个。

### 2.2 文献搜索要点

已知三篇 anchor（在 `PAPER_FRAME.md` §3）：
- **2605.21404** —— 审计 12 篇 benchmark 论文的 5 项披露字段；8 篇 agent 论文 **0 篇完整披露 harness**
- **2603.10044** —— 用 temp=0 消除执行随机性
- **Chen 2610.16067** —— 低功率设计夸大效应；给出 task 级聚合规范

需要补搜的方向：
1. agent evaluation 的 measurement validity / reproducibility 批判
2. harness / scaffold 对 agent 性能的影响（是否已有人做过标签级隔离实验）
3. LLM 评测中 `max_tokens`、推理预算作为混杂变量的讨论
4. 模型别名漂移 / API 版本不稳定对可复现性的影响
5. 空答 / abstention / 截断在评测中如何处理

**重点判断**：C1（harness-model interaction）是否已被人做过。
这是存在性主张，若已有同类工作，需要调整定位。

### 2.3 复盘要回答的问题（用 ai-topconf-idea 的框架）

1. **这是真问题吗？** 去掉我们自己定义的指标后，问题还存在吗？
2. **是否落入选题禁区？** 我们的产出里有 `trend_clustered.py`、`drift_table.py`
   两个工具 —— 这是否会被当成"造评测"而非方法贡献？
   > ⚠️ 这是最需要严肃对待的风险：本文没有提出新方法，
   > 而是做了度量有效性批判 + 工具。需要想清楚投什么 track、
   > 以及如何让它不被当成 benchmark 论文。
3. **novelty 是思想级还是命名级？** 去掉"harness-model interaction"
   这个词后，剩下的是什么？
4. **所以呢？** 这个问题造成什么真实后果？
5. 最强的一条到底是 C1 还是 C4？（我倾向 C4：连根因诊断本身都会过期，
   是元层面发现，且无法用"样本小"反驳）

### 2.4 复盘后的写作

目标：**5 页 extended abstract**，先投 workshop 试水。

主线建议（待复盘确认）：
C1（存在性，四层证据链）→ C2（聚合翻转）→ C4（时间漂移），
C3 作为贯穿性方法论支撑，度量失效（§5d/e/f）进 Limitation 与对策。

---

## 3. 工作方式（必须继承）

本项目在同一个问题上归因**错了五次**：
网络抖动 → 进程争抢 → 超时预算 → `max_tokens` 过大 → 两头堵且无可行窗口。
手写表格也错过两次：漂移格数（1 vs 实际 2）、分母（12 vs 实际 6）。

所以：
- **所有数字从原始 JSON 现算**，不要凭记忆或沿用文档旧数字
- 失败归因必须做**定向探针验证**
- 表格优先由脚本生成（`drift_table.py` 就是为此而写）
- 我们把这些失误过程写进了论文作为 C3 的证据

**表述纪律**：❌ 不写「确定性/必然/总是」 ✅ 写「高概率/在观测窗口内稳定/本底非零」

最近 commits：`3ccef0e`（二次验证）、`048cd31`（两头堵）、`64230e0`（多基座）、
`b4e763e`（drift_table）、`3b755b0`（两个度量问题）
