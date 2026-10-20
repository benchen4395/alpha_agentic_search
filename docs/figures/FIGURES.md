# 论文图表清单

生成方式分两类，**不可混用**：

| 来源 | 脚本 | 适用 |
|---|---|---|
| matplotlib，从实测数据生成 | `evals/paper_figures.py` | **所有数据图** |
| gpt-image-2，概念示意 | `evals/paper_concept_figures.py` | **仅机制/结构示意图** |

⚠️ 数据图绝不能用生成模型画：模型会编造数值和刻度，审稿人复核时
拿不出对应数据，学术上等同伪造图表。且数据图必须可随数据更新重跑。

---

## Figure 0 — 调用次数放大机制（概念图）

`fig0_amplification_concept.png`（选用 v1，另有 v2 备选）

**用途**：Introduction 的 teaser，说明本文要攻击的方法论问题。

**图注草稿**：

> Figure 0: Call-count asymmetry in two-arm agent evaluation. The baseline
> arm issues a single LLM call per question; the agent loop issues ≈7
> (measured: 6.6× across 10 base models). If each call independently fails
> with probability *p*, the per-question failure rate is *p* for baseline
> but 1−(1−*p*)^k for the loop. Since harness-induced failures are almost
> always scored as incorrect answers, the resulting bias points invariably
> toward "the arm with more calls is worse" — i.e. **a contaminated harness
> produces the conclusion "agents don't help" by construction, with no
> real effect required.**

⚠️ 图中 X 标记的密度（3/7）**仅为示意**，不代表实测故障率
（实测注入档位是 1%/2%/5%）。图注里已避免给出任何数字，
若审稿人追问，口径是"示意，非按比例绘制"。

**人工检查记录**（2026-10-20）：
- [x] 下方链条正好 7 个盒子
- [x] 文字拼写正确：baseline / agent loop / LLM
- [x] 无编造的数字、百分比、坐标轴
- [x] 纯黑白，灰度印刷安全
- [x] baseline lane 无 X 标记

---

## Figure 1 — 净差随 GAIA level 变化（数据图）

`fig1_level_stratified.pdf` / `.png`

左 (a) pooled 净差率 + Wilson CI + Cochran-Armitage 趋势检验；
右 (b) 逐模型，按 L3 排序。

**核心读数**：L1 +0.13pp (p=1.00) / L2 +0.42pp (p=0.74) / **L3 −4.73pp (p=0.007)**，
趋势 z = −6.62, p = 3.7e-11。

⚠️ **必须用百分点而非计数**：有效配对 L1=770 / L2=1181 / L3=338，
用计数画会把 L3 的幅度低估一个量级（−16 counts 实为 −4.73pp，
而 L2 的 +5 counts 只有 +0.42pp —— 差 11 倍而非 3 倍）。

---

## Figure 2 — η vs 注入率 p（数据图）

`fig2_eta_vs_p.pdf` / `.png`

左 (a) η 与预注册阈值 0.3；右 (b) 实测 Δ vs 调用次数放大的预测 Δ。

**核心读数**：p=0.048 档 η CI [−0.58,−0.02]、Δ CI [+1.29,+14.22]，
两者都不含 0——**但两者的下界都贴着 0，且 Δ 落在 ±9.6pp 噪声带内**。
正确读法：agentloop 在高故障率下实测高于线性预测（残差随 p 单调增），
但幅度未超出同条件下的执行随机性。不得写"显著更好"。

⚠️ 必须两个面板并排：η 的 CI 在 p 小时会发散（分母 pred→0），
只画 η 会让读者误以为"测量很糟"，而实际上 Δ 的 CI 是收紧的。

---

## Figure 3 — 空答率不对称（数据图）

`fig3_blank_asymmetry.pdf` / `.png`

对角线 = 两臂相等；点线 = 调用次数期望 1−(1−p)^6.6；
X 标记 = 污染对照点（claude 修复前 2.2% → 22.8%）；
右下 inset = 10 个干净基座的放大图。

**用途**：Discussion 里"检查清单"第 2、3 条的可视化。没有污染
对照点，读者无法判断"贴着对角线"算不算干净。

---

## 待补（P0/P1 跑完后）

- [ ] Figure 2 重绘：加入 stage-matched 对照（预测Δ=0 的那条线）
- [ ] Figure 4（新）：empty vs truncated 两种故障模式的 η 对比
- [ ] Figure 1 重绘：P0-2 的三个模型跑完后，逐模型面板会更满

---

## ⚠️ 2026-10-20 噪声底修正 —— 影响 Figure 2 的结论强度

stage-matched 四档已跑完（k_bl = k_al = 1.00，预测Δ ≡ 0，即零假设）：

| p | 有效n | 空答BL/AL | 净差 | Δpp | McNemar p |
|---|---|---|---|---|---|
| 0.01 | 114 | 1/1 | +0 | +0.00 | 1.0000 |
| 0.02 | 111 | 3/2 | **+13** | +11.71 | **0.0072** |
| 0.05 | 100 | 7/9 | +5 | +5.00 | 0.2668 |
| 0.20 | 79 | 19/21 | +3 | +3.80 | 0.6072 |

**这四档的预测Δ 都是 0，所以任何非零净差都是噪声的直接测量值。**

p=0.02 档总注入仅 5 次（BL 3 + AL 2），即便全部造成翻转，最大可能
净差也只有 ±5 —— 实测 +13，**至少 8 与注入无关**，却拿到 p=0.0072。
由四档（同 k、同题集、同模型，仅注入种子不同）估得单轮净差分布
[+0.00, +11.71, +5.00, +3.80] pp，SD = 4.88pp，**±1.96·SD ≈ ±9.6pp**。

**尺度必须用百分点，不能用计数**：四档有效配对数从 114 掉到 79
（高档空答剔除更多），直接对计数求 SD 会把分母差异混进离散度。
早期按计数算出的 ±13 作废，以 ±9.6pp 为准。

**后果：全局注入档的全部净差（零注入 −5、p.01 −3、p.02 +4、
p.05 +6、claude −3，单位 pp）都落在 ±9.6pp 噪声底之内。**

→ Figure 2 的"过度补偿"（p=0.048，Δ=+7.33pp，CI [+1.29,+14.22]，
  η=−0.30 CI [−0.55,−0.05] 带星号）必须从**既成结论**降级为
  **"高于噪声底、待多轮确认"**。caption 不得再写"显著更好"。

  **已落实**（`evals/paper_figures.py`，commit 43ae5e0 / 1dfd51e）：
  Δ 面板已画出 ±9.6pp 灰色噪声带，三个实测点（−0.43 / +5.60 / +7.33pp）
  全部落在带内；终端输出对带内档位打 `⚠️噪声内`。
  这是本图最该传达的信息 —— **CI 不含 0 不等于效应真实**，
  bootstrap CI 只度量抽样误差，度量不到跑次间的执行随机性。

→ 根因：McNemar 假设配对吸收全部干扰，但两臂都是**随机系统**
  （温度采样、检索非确定、远端模型静默漂移）。同一题在两臂的
  随机性是**独立**的，不会相消。配对只消掉题目难度，消不掉执行随机性。

→ p=0.20 档额外暴露剂量饱和：空答从 ≤9 跳到 19/21，剔除 37 对，
  有效 n 掉到 79。高注入档靠"问不出答案"而非"答错"体现损伤，
  严格口径会把它们剔除 —— 这正是必须做双口径的原因。
  （此前记的 n=74 / 净差 +4 是跑到 74 行时的部分数据读数，已作废。）

**注意**：±9.6pp 来自四个**不同注入种子**，仍混有少量真实注入
（p=0.02 档全程仅 5 次），是噪声底的**保守上界**。
`run_noise_floor.sh`（FAULT_P=0，repeat=5，目标 1160 行）正在跑，
它给出纯执行随机性的独立估计。`paper_figures.py` 已内置自动切换：
一旦该文件满足 ≥3 轮且 ≥90% 行数，就改用零注入实测分布的 SD，
标注同步从 `stage-matched tiers (interim)` 变为零注入来源。
以它的结果为准更新本节。
