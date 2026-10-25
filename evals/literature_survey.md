# 文献定位（Literature Survey）

> 目标：确定本文在 2026 年文献中的精确位置，为写作提供引用框架。  
> 检索截止：2026-10。重点覆盖 2026-06 之后的工作。

---

## 0. 核心定位（一段话版本）

本文从三个方向做出贡献：(1) 在 QA 评测域对「测量/口径效应 > 架构效应」的跨域实证；(2) **故障容忍系数 η** 作为 agent 架构的可标定增益参数；(3) 一套可复用的 harness 完整性检查清单。这三条均有文献支撑但无直接前作覆盖，`2610.16067` 是同期（concurrent）独立工作，从软件测试角度用故障注入审计 oracle，与我们在方法论上形成互补而非竞争。

---

## 1. 最近的邻居：2605.23950

**Stop Comparing LLM Agents Without Disclosing the Harness**  
Zhang et al.（Tulane / Rutgers / Virginia Tech），2026-05-07

这是与我们在动机上最接近的论文，也是我们的直接理论依据。

**核心主张（Binding Constraint Thesis）**：对 frontier 模型做长期任务评测时，harness 方差 HV 常常等于甚至超过模型方差 MV。当前评测把 {model, harness} 联合分数归因给模型，是系统性误归因。

**受控实验**（3 模型 × 3 harness，SWE-bench Verified subset-100）：
- HV = 18.48 pp²，MV = 2.37 pp²，**比值 7.80×**
- 9 个模型对/harness 对比较中，**6 个出现排序反转**
- 单个 harness 切换移动 GLM-5.1 达 13.0pp；模型切换只移动 2.5–5.0pp

**与我们的关系**：

他们在附录 C 提出了「扰动压力测试」协议（context ordering shuffle、tool output noise ε∈{0.01,0.05,0.10}），并明确标注：

> *"The following protocol follows directly from the theory; **it has not been run**, and we record it here for future work rather than as evidence for the thesis."*

**我们的工作正好执行了他们没有执行的这个实验**，只是换成了更具语义意义的故障类型（工具调用失败而非数值噪声），并引入了 η 作为响应增益的标量度量。我们的负结果（η = −0.26）直接回应了他们「control lag → failure cascade」的理论预测。

**引用策略**：在 Introduction 引用其 HV/MV 数字作为方向性背景，在 Method/Hypothesis 节引用其附录 C 作为「我们检验的公开未完成预测」，在 Discussion 引用其 Binding Constraint Thesis 作为我们结果的理论框架。

### ⚠️ 1.1 补充查证（2026-10-22）：该文不能用来缓解单 harness 质疑

曾设想「若该文用不同 harness 得同向结论，即可引用代替自跑控制流变体」。
**查证原文后结论相反** —— 该文的全部贡献就是证明换 harness 会导致结论反转，
所以引用它**强化**而非缓解对我们的质疑：

- `HV=18.48 pp²` vs `MV=2.37 pp²`，比值 **7.80×**
- 9 个模型对/harness 对比较中 **6 个排序反转**
- 单换 harness 移动 GLM-5.1 达 13.0pp；单换模型仅 2.5–5.0pp
- 引用的 HAL 数据：同一模型跨 scaffold 差 **34pp**（Claude Sonnet 4.5 68%→34%），
  o4-mini 近 **48pp**

⚠️ **自指困境**：我们已在 Introduction 用其 HV/MV 作动机。审稿人只需把
7.80× 和 34pp 摆出来，问「你凭什么认为 L3 的 −4.7pp 不是 harness artifact」。
纯文字收窄主张挡不住带数字的反驳。

**但同时查到两个对我们有利的事实**：

1. **该文未按难度分层报告结果。** `difficulty` 只出现在抽样构造中
   （stratified by difficulty，seed 42，保持 39/52/8/1 配比），
   **Table 2 报的是聚合 pass@1**。他们有分层样本却报聚合数字 ——
   这正是本文主张「聚合掩盖分层效应」所指的做法。
2. **附录 C 扰动压测至今未执行**（原文确认 "has not been run"）。

**→ 修正后的应对**：不反驳该文，而是**接入其框架**。按其定义，我们的
agentloop 臂本身即一个 harness 配置（baseline 更接近其 H1），我们测的 Δ
就是 HV 的一个分量。故控制流变体改为「在本文设置下实测分层 HV/MV
并与 7.80× 对标」。详见 `PAPER_PLAN.md` §2 修正后方案。

---

## 2. 同期工作：2610.16067

**When Agent Evaluation Becomes Unreliable: An Empirical Study of Oracle Failures and Configuration-Dependent Measurement in an LLM Agent Benchmark**  
Junjie Chen，南京理工大学，2026-10

这是**同期独立工作**（concurrent work）。发表时间（2026-10）与我们的实验设计时间重叠，未有交叉引用。

**他们做了什么**：把软件测试的 oracle 审计技术（mutation testing 谱系）用于 agent 基准，对 τ-bench 的 reward function 注入 7 类 oracle 缺陷，测量检测灵敏度/特异度。发现一个真实的 oracle 缺陷：`Env.calculate_reward()` 在哈希后未还原数据库状态，导致独立 harness 读到参考答案的 state，成功率从 94.3% 虚报到 65.5%（−28.8pp）。

**与我们的结构性差异**：

| 维度 | Chen 2610.16067 | 本文 |
|---|---|---|
| **注入对象** | 评测 oracle 自身（reward function 的软件缺陷） | agent 执行路径（工具调用故障，受控发生率 p） |
| **度量** | oracle 的**检测率**（发现/未发现，二值） | agent 的**响应增益** η（连续，可跨架构比较） |
| **问题** | *仪器是否能发现自己的缺陷？* | *agent 对执行故障的增益是多少？* |
| **目标** | 测试工具软件的正确性 | 标定架构的故障容忍特性 |
| **变号报告** | 跨 task domain 效应变号 → 收窄至被测 configuration | 跨 p 档 η 变号 → 同样收窄 |
| **预注册** | OSF + deviation log | η < 0.3 → verdict ③ 预声明 |

**引用策略**：在 Related Work 中并排引用，强调「独立、同期、互补」——他们审计的是评测基础设施软件的可靠性，我们测量的是 agent 架构的故障容忍增益。两者共同构成「把软件工程质量保障引入 agent 评测」这一方向的两块不同拼图。

---

## 3. 强支撑：2603.10044

**Safety Under Scaffolding: How Evaluation Conditions Shape Measured Safety**  
David Gringras（Harvard），2026-10-01。OSF 预注册，60,112 次评测。

**核心发现**：
- 呈现格式（选择题 vs 开放式）改变测得安全性 **5–20pp**，原因是 answer extraction vs LLM judge 的判分差异，而不是潜在安全性的变化。
- 方差分解：**benchmark 选择解释 15.1%**，**scaffold 架构只解释 0.5%**（相差 33 倍）。
- map-reduce scaffolds 会剥离答案上下文，造成表面性能下降——测量伪影，不是能力退化。

**与我们的关系**：同方向，不同域。他们在安全基准（refusal rate）上展示「口径/格式效应 >> 架构效应」，我们在 GAIA QA 准确率上给出独立证据。双口径（口径A/B 对空白答案的不同处理）是 QA 域的类比物。

**引用策略**：在 Introduction 引用其 15.1% vs 0.5% 作为「我们方向在安全域的先例」；在 Discussion 指出我们在 QA 域复现了同一方向的效应，两个域的汇聚构成更强的证据链。

### ✅ 已核（2026-10-23）：bootstrap / NNH 具体实现

此前标记为"已读至 60k 截断"，现补全。

**bootstrap**（§3.7）：
> "interval estimates for the risk difference are obtained via
> **case-cluster bootstrapping (B = 2,000, seed 42)**"

聚类单位 = case（题目）。→ 与本文的 bootstrap **同构**：
都只重采样题目，都只覆盖题目抽样不确定性，都看不见跨跑批执行随机性。

**NNH**：RD = −7.3pp，1/0.073 = 13.70 → NNH = 14 ✓ 与原文一致。
就是风险差倒数，无额外处理。

### ⚠️ 重要订正：它不需要扣执行随机性，因为它用设计消除了

§3.2 明确写道：

> "**Temperature was set to 0** for all models that support this parameter,
> **with seeds fixed when supported**."

→ temp=0 + 固定 seed，执行随机性被压到接近 0，**无需事后扣除**。
它还有另一层保护：MDE 按独立观测算（原文自称
"relatively pessimistic estimate"），偏保守而非偏乐观。

**因此 d80ad16 里"三篇 harness 文献都没扣执行随机性"的说法过宽，必须收窄。**
准确表述是三种不同处理方式：

| 文献 | 执行随机性如何处理 | 是否合法 |
|---|---|---|
| 2603.10044 | temp=0 + 固定 seed，从**设计上消除** | ✅ 合法 |
| 2605.23950 | 未扣，也未声明温度控制 | ⚠️ 缺口 |
| 2605.27922 | 未扣，明示其方差 "not repeated-run stochastic variance" | ⚠️ 缺口 |
| **本文** | 无法消除 → **零注入 5 轮实测 SD=2.09pp 后扣除** | ✅ |

### 为什么本文学不了 temp=0

两条硬约束：
1. **本项目并非全零温度**：router=0.0 但 rewriter=0.2
   （见 `src/core/llm_client.py:999`），多 stage 采样参数本就不同。
2. **更根本的是：即使全部置零也不够**。agent loop 的不确定性来自
   检索结果顺序、工具调用时序、多轮上下文累积，不只是采样温度。
   **实证**：零注入 5 轮同配置重跑实测净差 SD = 2.09pp —— 若流水线
   真是确定性的，这个值应为 0。它不是 0，这就是直接反证。

→ 所以本文的贡献不是"别人都错了我对了"，而是：
  **当实验设计无法消除执行随机性时（agentic 场景普遍如此），
  必须实测并扣除**，而现有 agentic harness 文献
  （2605.23950、2605.27922）两者都没做。
  2603.10044 作为**正面范例**引用，不作为反例。

---

## 4. 方法参照：2602.22953

**General Agent Evaluation**  
IBM Research + MIT（Bandel et al.），2026-02

首个系统性比较 tool-calling / MCP / code-generation / CLI 四类 agent 架构在同一基准、同一底座模型上的工作。5 架构 × 5 LLMs × 6 基准。**统计方法：McNemar 检验**，提供开放 leaderboard。

**引用策略**：在 Method 节引用作为「配对 McNemar 用于 agent 架构比较的先例」。为我们的统计选择提供合法性。

---

## 5. 广度佐证：2608.00794

**Measurement Without Validity: The Compounding Reliability Problem in Agentic AI Evaluation**  
Red Hat / Alma Mater Europaea，2026-08-05

三层复合效度模型：V_total ≤ V1（任务生成） × V2（模拟器校准） × V3（自动判分）。

调查 55 篇 agentic eval 论文：
- **82% 的 IRR 指标存在结构性错配**（V3 崩塌）
- 10 个流行基准中 **7 个**存在任务效度缺陷（V1）
- simulator 间方差高至 **9pp**（V2）

**引用策略**：在 Introduction 用作「领域背景」——我们的问题不是孤立个案，而是 82% 的评测工作共有的系统性问题。我们的双口径空白率探针可以定位为一个具体的、可自动化的 V3 检测工具。

---

## 5.5 ⚠️ 新查（2026-10-23）：Harness-Bench 2605.27922 —— 最直接的竞品兼佐证

**Harness-Bench: Measuring Harness Effects across Models in Realistic Agent Workflows**
北大 + 奇元科技，2026-05-27。代码 `github.com/Qihoo360/harness-bench`

规模：6 个可配置 harness × 8 个模型后端 × 106 任务 = 5,088 条轨迹
（另加 Codex 106 条，共 5,194）。

### 为什么必须处理它

这是**到目前为止与本文最接近的工作**，标题里就是"measuring harness
effects"。不引用会被直接质疑；引用方式不当会被说成"你只是小规模重做"。

### 事实：它和我们测的不是一回事

| | Harness-Bench | 本文 |
|---|---|---|
| harness 单位 | **完整系统**（OpenClaw / NanoBot / Hermes…） | **单旋钮**（`max_hops` 1/2/4） |
| 变的是什么 | 6 个不同团队写的 agent 栈 | 同一份代码的一个参数 |
| 能回答 | 配置之间差多少 | 某个机制是否因果性地影响结果 |
| 任务 | 106 个自建沙箱任务 | GAIA（公开、可比） |
| 难度分层 | ❌ 无（按 workflow 类别分） | ✅ L1/L2/L3 |

它自己在 §3.1 和 §4.2 反复声明：结果应读作
"configuration-level diagnostics of model–harness pairings,
**not as causal decompositions of individual harness mechanisms**"。

→ **它明确放弃了因果分解，而那正是本文做的事。** 定位互补，不是竞争。

### ⚠️ 关键发现：它的方差口径没有扣除执行随机性

原文 §4.3 定义 harness dependence 时写道：

> "This variance reflects cross-harness variation over the fixed task suite,
> **not repeated-run stochastic variance**."

即它的 HV **混入了跨跑批执行随机性，没有任何噪声底扣除**。

这与本项目 2026-10-23 修掉的 bootstrap CI 问题**完全同构**：
bootstrap 只看见题目抽样方差、看不见跨跑批方差（见 PAPER_PLAN §1.4）。
Zhang 2605.23950 的 7.80× 同样没有做噪声底扣除。

**本文的做法是唯一带噪声底的**：
HV 必须超过同配置零注入 5 轮实测噪声底的 2 倍才算真实 harness 效应。
实测 L1 2.80 vs 1.58 / L2 0.62 vs 7.78 / L3 0.00 vs 35.99 pp²，三层均未超。

→ 这是一条**可直接写进 Contribution 的方法论差异**：
  现有 harness 效应文献（2605.23950、2605.27922）报告的 HV
  都**未区分 harness 效应与执行随机性**。本文给出噪声底扣除协议。

### 它的一个结论**正面佐证**我们，但同时限定外推

原文 §4.3：

> "stronger model backends tend to achieve higher mean scores while
> exhibiting **lower cross-harness variance**"

我们的 harness 变体只跑了 `gpt-5.6-terra`（强基座），测得 HV≈0。
按它的规律，这**正是预期结果** —— 强基座对 harness 不敏感。

但这把刀是双刃的：
→ ✅ 可写："我们在强基座上观测到的 HV≈0 与 Harness-Bench 的
   model-strength × harness-sensitivity 规律一致。"
→ ⚠️ 必须同时写："因此本文的 harness 不敏感结论**不能外推到弱基座**。"
   这条限制此前只写了"只测 1 个旋钮"，现在还要加"只测 1 个强基座"。

### 引用位置

1. **Related Work**：与 2605.23950 并列，说明 harness 效应已是独立研究方向
2. **Method**：对比方差口径 —— 两篇都未扣噪声底，本文扣了
3. **Limitations**：引其 model-strength 规律，主动声明单强基座的外推边界

---

## 6. 基础设施参考

**2605.15184 — Is Grep All You Need? How Agent Harnesses Reshape Agentic Search**（PwC，2026-05）  
116 题 LongMemEval，grep vs 向量检索 × Chronos / Claude Code / Codex / Gemini CLI。关注检索策略 × harness 架构的交互，不研究测量偏倚。**引用目的**：证明「harness 真实改变 agent 行为」，是我们研究问题的动机依据之一。

**2607.12227 — Rethinking Harness Evolution**（Allen AI / UW，2026-07）  
研究对象是「agent 能否改进自己的 scaffold」，即进化协议的效度。**与我们的研究对象不重叠**，引用为背景。

**2606.05241 — Search-Time Contamination**（NTU / Alibaba，2026-06）  
基于信息泄漏的污染机制（答案出现在检索文档中）。**正交机制**，在 Related Work 中简短对比，与我们的 harness 结构性偏倚属于不同的偏倚来源。

**2605.07769 — Coding Agents Don't Know When to Act**  
显式测量 incorrect abstention rate，跨模型和 harness。**引用目的**：证明弃权率（空白率）是评测界已有共识的度量维度，为我们的双臂空白率不对称探针提供方向性支撑。

**2503.16416 — Survey on Evaluation of LLM-based Agents**（IBM/MIT，2025-03）  
综合性综述，用于 Introduction 的大背景铺垫。

---

## 6.5 ✅ 已核（2026-10-23）：GAIA 没有独立 harness 规范 —— 这个"没有"可被引用

**What Twelve LLM Agent Benchmark Papers Disclose About Themselves:
A Pilot Audit and an Open Scoring Schema**
Moghadasi & Ghaderi（BrightMind AI + Texas Tech），2605.21404
仓库 `github.com/mahdinaser/reprobe-audit`

原待补项问「GAIA 官方是否有独立的 harness 规范或可重复性研究」。
**答案是没有**，而这篇把"没有"量化成了可引用的数字。

### 它的做法

5 字段审计 schema，每字段打 {0, 0.5, 1}（absent / partial / disclosed）：
benchmark identity、**harness specification**、inference settings、
cost reporting、failure breakdown。审 12 篇（8 agent + 4 经典静态），
GAIA 是 8 篇 agent 之一。

### 三个可直接引用的数字

| 发现 | 数值 |
|---|---|
| agent 基准平均披露分 | **0.38 / 1.0** |
| 经典静态基准平均 | 0.66 |
| 8 篇 agent 中完整披露 harness 的 | **0 篇** |
| 8 篇 agent 中披露推理成本的 | **0 篇**（该字段均值恰为 0.00）|

原文：
> "none of the eight fully disclose a content-addressed container image
> of the evaluation environment"
> "The harness field is universally partial. Seven of the eight agent
> benchmarks score 0.5; one scores 0.0. **Zero score 1.0.**"

→ 即 **GAIA 的 harness 规范是 partial（0.5），官方没有可复现的环境规范**。
  我们此前把"单 harness"当作需要辩护的弱点 —— 实际上
  **整个领域没有一篇做到**，这改变了该弱点的性质。

### 它命名的 5 种失效模式，我们中了几种

| 失效模式 | 本文是否中招 |
|---|---|
| **harness drift**（两篇用不同 scaffold 却都不 pin） | ❌ 未中：同一份代码，`max_hops` 是唯一变量 |
| **silent subsetting**（子集化但不说） | ❌ 未中：232/464 行数、配对数均显式记录 |
| **decoding underspecification** | ⚠️ **部分中招**，见下 |
| **cost invisibility** | ❌ 未中：有成本表，LLM 调用数 6.6× 实测 |
| **grader opacity** | ❌ 未中：双口径判分规则显式写明 |

### ⚠️ 自审结论：我们在 inference settings 上有真实缺口

按其 codebook，inference 要达"disclosed"需同时给出
**采样方法 + 每题 pass 数 + 引擎 + run date**。逐条对照：

- ✅ pass 数：2 reps，显式
- ✅ run date：DATA_PROVENANCE 有逐模型跑批时间表
- ⚠️ 温度：代码里有（router=0.0 / rewriter=0.2），但**未写进 provenance 文档**
- ⚠️ 引擎：多 provider 混用，**未逐模型记录**

其 codebook 明确："'Greedy decoding' alone is not enough" ——
按此标准我们当前是 **partial（0.5）**。

**→ 待办（投稿前，低成本高收益）**：在 `DATA_PROVENANCE.md` 补一张
inference settings 表，逐模型列 温度 / provider / 引擎 / 调用日期。
这是纯文档工作，不需重跑，但能把该字段从 0.5 提到 1.0。

### 引用策略

1. **Limitations**：引 0.38 / "zero score 1.0"，说明单 harness 不是本文
   独有的弱点，而是该领域的普遍状态 —— 把辩护从"我们不够好"
   转为"现有实践的共同上限"。
2. **Method**：引其 5 字段 schema 作为本文披露规格的组织框架，
   并主动报告本文的自审分（含上面那条 partial）。
   主动报告缺口比被审稿人指出来强。
3. ⚠️ **不可引为"方法论先例"**：它自己声明是单审计员一遍打分的
   pilot（"a multi-rater audit is the natural next step"），
   且明确 "disclosure is a necessary but not sufficient condition"。
   只能引其**描述性统计**，不能引其分值作为质量背书。

---

## 7. 论文定位图

```
                     「架构效应」被高估
                    ┌──────────────────────────────┐
                    │  2603.10044 (Harvard)         │  安全域，格式 vs 架构
    已有             │  2605.23950 (Tulane et al.)   │  长任务，HV/MV 比值
    文献             │  2608.00794 (Red Hat)         │  82% 评测有 V3 问题
                    └──────────────────────────────┘
                              ↓  我们在 QA 域独立复现

                     「故障注入进入 agent 评测」
                    ┌──────────────────────────────┐
    同期             │  2610.16067 (NJUST)           │  oracle 审计，检测率
    工作             │  本文                          │  架构增益 η，容忍系数
                    └──────────────────────────────┘
                              ↑  独立、互补、不同对象

                     「η 作为可标定增益参数」
                    ┌──────────────────────────────┐
    本文             │  η = 实测Δ / 线性预测Δ         │  跨架构、跨 p 档可比较
    新颖点           │  GAIA，11 模型，三档 p         │  负结果关闭公开预测
                    └──────────────────────────────┘
```

---

## 8. Contribution 草案（基于上述定位）

**C1. 预注册大规模实验**  
11 模型 × GAIA，三档受控故障率（p = 0.01 / 0.02 / 0.05），232 × 3 = 696 个 (model, rep) 对。设计、预分析预注册，数据与脚本全开放。

**C2. 检验 2605.23950 的公开理论预测**  
「control lag → failure cascade → 架构有害」在 GAIA 上被证伪。η = 0.11 / −0.61 / −0.30，均值 −0.26，Pooled B net = −10，p = 0.6010，effect −0.44pp，95% CI [−1.91, +1.04]。Agentloop 的多跳冗余提供故障补偿而非放大，是 QA 任务的结构性保护。

**C3. 故障容忍系数 η**  
将 agent 架构建模为对执行故障的传递函数，η 为其增益。η ≈ 1：无冗余补偿（线性传递）；η < 1：冗余容忍；η > 1：放大（有害）；η < 0：反转（冗余超补偿）。提供估计方法（配对 McNemar + bootstrap CI）和在符号不稳定时的报告规范。这是文献中对该量的首次定义和实测。

**C4. Harness 完整性检查清单**  
(a) 双口径符号一致性（口径 A 与 B 是否同向）；(b) 两臂空白率不对称（AL 与 BL 空白率差异作为 harness 偏倚诊断）；(c) 逐 k 分层净差稳定性。作为实用工具交付，可独立于本文复用。

---

## 9. 写作时的引用位置

| 位置 | 引用 | 用途 |
|---|---|---|
| Introduction §1 | 2605.23950 HV/MV=7.80×；2603.10044 15.1% vs 0.5% | 动机：架构效应被高估是实证问题 |
| Introduction §2 | 2608.00794 82%；2602.22953 McNemar | 领域背景；统计方法先例 |
| Related Work §A | 2605.23950（附录 C 未执行） | 我们检验的公开预测 |
| Related Work §B | 2610.16067 | 同期工作：oracle 审计，互补 |
| Related Work §C | 2603.10044；2605.15184；2607.12227 | 邻近方向 |
| Method §故障注入 | 2610.16067；mutation testing (Jia & Harman 2011) | 方法谱系 |
| Method §双口径 | 2605.07769 | 弃权率度量的先例 |
| Result §η 变号 | 2610.16067 §4.2/§6（跨域变号 → 收窄范围） | 为三档不一致提供合法先例 |
| Discussion | 2603.10044；2608.00794；2605.23950 | 汇聚结论：QA + 安全 + 长任务三域一致 |

---

## 10. 待补项（正式投稿前）

- [x] 确认 τ-bench 是否在 GAIA 相关工作中有引用（2610.16067 用的是 τ-bench，不是 GAIA）
      → 已确认**三重不重叠**：数据集（τ-bench vs GAIA）、注入对象（reward function
        软件缺陷 vs agent 执行路径）、度量（检测率二值 vs η 连续）。仅作同期互补引用，
        **不能**充当跨 harness 证据。
- [x] 核查 2603.10044 full text 的 bootstrap/NNH 具体实现（已读至 60k 截断）
      → **已核（2026-10-23）**，详见 §3。
        bootstrap = case-cluster, B=2000, seed=42，聚类单位 case（题目），
        与本文同构；NNH = 1/0.073 = 13.70 → 14，即风险差倒数。
      → ⚠️ **连带订正 d80ad16**：它用 temp=0 + 固定 seed 从设计上消除了
        执行随机性，**无需扣除**。此前把它列为「三篇都没扣」的反例是错的，
        已改为正面范例。主张收窄为「当设计无法消除时必须实测扣除」。
- [x] 核查 2610.16067 §6 threats to validity 全文，对标其适用范围声明措辞
      → **已核（2026-10-23）**。她的自我设限强度远高于我们，三条直接可借：

      (a) ⚠️ **最重要：她的主推断用题目聚类 t，我们此前只有 McNemar。**
          §3.5 原文："the unit of randomisation we care about is the task,
          so the primary inference is a task-clustered interval: we
          aggregate the paired difference within each task, take the mean
          across tasks, and use the t(G−1) reference distribution"
          → 已补做（`--only looq`，E 节末）。结果冲击 L3 主线：
            McNemar  n=338  Δ=−4.73pp  p=0.0070
            聚类 t   G=17   Δ=−4.83pp  p=0.1071  CI=[−10.83,+1.17] 覆盖0
            点估计几乎一致，分歧全在 SE。详见 PAPER_PLAN §1.0 修正三。
          → 同期工作已采此口径，我们若只报 McNemar 会被判选择性报告。

      (b) **低功效达显著 ≠ 设计能分辨**，可直接引用其措辞：
          "An interval that excludes zero is evidence that the contrast
           in these data is not zero. It is not evidence that the design
           can resolve a difference of this size ... a low-power design
           that reaches significance tends to overstate the effect."
          她对自己 1.11pp 的对比实测 17% power，主动降格为 observation
          而非 finding —— 这正是我们 L3 该采取的姿态。

      (c) **跨域变号 → 收窄到被测配置，并"retire"原主张**：
          其 retail +6.67pp vs airline −5.33pp，差值 CI 排除 0。
          处理方式是明确写 "the effect does not generalise, so we report
          it as a boundary"、"that is the claim we retire"。
          → 我们的 η 跨 p 档变号应照此措辞，而非含糊带过。

      另记其两条可借的诚实做法：区分 primary/conservative 两个分母并
      "do not mix them"；漏检项点名而非汇总掩盖（"named rather than
      summarised away"）—— 对应我们 Table 6 的口径分列原则。
- [x] 确认 2605.23950 附录 C 的具体 ε 取值与我们的 p 档的可比性，在 Discussion 明确说明异同
      → 其 ε∈{0.01,0.05,0.10} 是**数值乘性噪声** N(1,ε²)，只扰动 tool output 里的
        数字，文本与错误码保持不变；我们的 p∈{0.01,0.02,0.05} 是**工具调用失败率**
        （empty / garbage / truncated）。量纲不同不可直接比，但档位区间重叠，
        Discussion 中说明「我们换成了语义更强的故障类型」。
      → 另两项确认：该协议**至今未执行**（原文 "has not been run"）；
        其 Table 2 **未按难度分层**（difficulty 仅用于 seed=42 的抽样构造，
        保持 39/52/8/1 配比），这一点反过来支持本文「聚合掩盖分层」的主张。
- [x] GAIA 官方是否有独立的 harness 规范或可重复性研究
      → **已核（2026-10-23）：没有。** 且这个"没有"本身是可引用的实证结论。
      → 证据：**2605.21404**（Moghadasi & Ghaderi，BrightMind AI + Texas Tech）
        《What Twelve LLM Agent Benchmark Papers Disclose About Themselves》
        用 5 字段 schema 审计 12 篇基准论文（8 agent + 4 经典静态），
        GAIA 是被审计的 8 篇之一。详见 §6.5。
- [x] **补查 2026-06 后的 harness 效应文献（2026-10-23）**
      → 查到 **2605.27922 Harness-Bench**（北大+奇元，5194 条轨迹），
        是迄今与本文最接近的工作，此前漏收。详见 §5.5。
      → 三条结论：
        (a) **定位互补不冲突**：它变的是 6 个完整 agent 栈（配置级诊断），
            本文变的是同一份代码的单个旋钮（机制级因果）。
            它自己声明 "not as causal decompositions of individual
            harness mechanisms"，正是放弃了本文做的事。
        (b) ⚠️ **它的 HV 未扣执行随机性**（原文明示 "not repeated-run
            stochastic variance"），与 2605.23950 的 7.80× 同样没扣。
            → 本文是三者中唯一带噪声底扣除的，可写进 Contribution。
        (c) 其 "强基座 → 更低 cross-harness variance" 规律**正面佐证**
            我们在 terra 上测得 HV≈0，但同时限定外推：
            本文的 harness 不敏感结论不能推广到弱基座。
      → 尚未查：ClawMark(2604.23781)、ClawBench(2604.08523)、
        Claw-Eval(2604.06132)、Terminal-Bench(2601.11868)、
        HAL(2510.11977)。均为 benchmark 资产类，与本文方法论主张
        交集小，优先级低于上面三项未勾选条目。

---

## 11. 🔴 新框架文献定位（2026-10-25）：C1 是否已被人做过

> 本节服务于 `PAPER_FRAME.md` 的 C1–C4 框架（度量有效性批判），
> 与 §1–§10 的旧框架（η / 故障注入）不是同一篇论文的定位。
> 旧节保留作为引用素材库。

### 11.1 检索范围

| 方向 | 检索词样例 | 结果 |
|---|---|---|
| harness × model 交互 | harness model interaction confound attribution | 概念被承认，无隔离实验 |
| 单 token / 格式致灾难失败 | XML tag empty output single delimiter ablation | **零命中**（最接近是 Structure Tax） |
| 模型别名漂移 | silent model updates behavioral drift same alias | 有 2 篇直接相关 |
| max_tokens / 推理预算混杂 | token cap truncation measurement artifact | 有 1 篇高度同构 |
| 空答 / 弃权 / 截断的分母处理 | abstention finish_reason length denominator | 有明确先例 |

### 11.2 结论：**C1 的概念被承认，但 C1 的实验没人做过**

**概念层面已被承认**（所以不能声称「首次发现 harness 与模型会交互」）：

1. **2605.23950**（Tulane et al.）在方差分解里**写了** interaction 项：
   `Var(B) = MV + HV + interaction`。但原文明确：
   > *"We do not estimate these metrics on the 3×3 grid. Instead, we
   > specify them as reporting requirements for future harness-aware
   > evaluations."*

   → **交互项是被定义但未被估计的**。这是本文最精确的定位缺口。

2. **2606.09498 Self-Harness**（上海 AI Lab）整篇方法建立在
   "a harness that works well for one model may be suboptimal for
   another" 之上，但把模型特异的 harness 敏感性当作**优化机会**
   （为每个模型搜最优 harness），而非**效度威胁**。无隔离实验。

3. **Princeton SAGE** trends 页面原话：
   > *"the same scaffold may not interact with all models in the same way,
   > complicating the separation of model from scaffold attribution"*

   → 已是 survey/blog 级的公认说法。**本文不能把它当新观察卖。**

**实验层面无人占位**（这才是 C1 可卖的东西）：

| C1 的具体做法 | 现有文献是否做过 |
|---|---|
| (a) 把效应钉到**单个 XML 分隔符 token**，带干净对照臂 | ❌ 无 |
| (b) **机制签名** `stop` + `reasoning_tokens=0` 区分「不生成」与「生成过多被截断」 | ❌ 无 |
| (c) 框定为**单侧摧毁一个实验臂、朝着待检验假设的方向伪造零结果** | ❌ 无 |
| (d) 同别名跨期复测该机制是否时间稳定 | ❌ 无 |

→ **定位句**：2605.23950 把 interaction 项写进了报告规范却没有估计它；
本文给出该项的一个**最小可复现实例**，并证明它不只是方差，而是
**能单侧摧毁实验臂的效度威胁**。

### 11.3 最近的竞品：2610.12056 Structure Tax（PayPal）

**事实**：输出 schema 的字段顺序 (A,R) vs (R,A) 造成灾难性退化 ——
GSM8K XML 在 (A,R) 下 **10.98%**，(R,A) 下 83–87%。用自回归因果性解释
（答案字段在推理字段之前 → 模型必须先承诺答案）。
附录 A.3 报告 free-form 空抽取率 29.8% / 45.2%，归因于 Gemma3-4B parser bug。

**与 C1 的三点结构性差异**：

| | Structure Tax | 本文 C1 |
|---|---|---|
| 扰动位置 | **输出** schema 的字段顺序 | **输入** prompt 里的一个分隔符标签 |
| 度量 | accuracy | blank rate（+ 机制签名） |
| 机制解释 | 自回归承诺顺序 | 未给因果机制，只给可复现触发条件 |
| 时间维度 | ❌ 无 | ✅ 同别名跨期复测（C4） |
| 效度框定 | 「选 schema 要小心」 | 「它会朝假设方向伪造零结果」 |

⚠️ **风险**：审稿人可能说「这就是 Structure Tax 的另一个实例」。
**应对**：承认同属 format sensitivity 谱系，但强调本文的增量是
**(输入侧 + 单 token + 机制签名 + 时间不稳定性)** 这个组合，
且 Structure Tax 恰好**没有**时间维度 —— 而 C4 证明这类诊断会过期。

**必引**：Sclar et al. ICLR 2024（format spurious features）作为谱系源头。

### 11.4 C4 的邻居（两篇，需在 Related Work 处理）

1. **Silent Updates: Measuring and Closing the Post-Deployment
   Disclosure Gap**（AIES）—— 部署后行为漂移与披露缺口。
   与 C4 同方向，但关注**披露制度**，不做机制级复测。

2. **Same Prompt, Different Answer: Exposing the Reproducibility
   Illusion in Large Language Model APIs**（Research Square, 2026-03-13）
   —— 直接命中 C4 的主题。⚠️ **尚需核 scope**：若它已做同别名跨期
   复测，C4 的新颖性需退到「被复测的对象是一个已定位的故障机制，
   而非一般准确率」。

→ **C4 的差异化点（当前判断）**：上述两篇测的是**性能/答案漂移**；
C4 测的是**诊断结论本身的漂移** —— 我们先定位了一个机制（C1），
11 天后复测发现 18 格中 3 格方向翻转，即
**根因诊断会过期**。这是 meta 层的，目前未见占位。

### 11.5 §5(f) max_tokens 两侧封堵的文献支撑

**2609.38699 Budget Boundary Effects in Test-Time Mathematical
Reasoning**（Yantong AI，NeurIPS 2026 Workshop）—— 与 §5(f) 高度同构。

可直接引用的三条：

1. **它也只把 `finish_reason=stop` 计入合格池**：
   > *"Only returned records with `finish_reason=stop` and a valid parsed
   > answer enter either selector."*

   → 为本文「错误行不计入分母」「det 签名用 finish_reason」提供同口径先例。

2. **它观测到截断地板（truncation floor）**：high archive 下
   768/2400 的首次回答直接撞 32,768 token 生成上限 → 弃权率
   在所有预算档上恒为 **32.00%**。原文强调这是
   *"an observed consequence of the inherited generation cap and our
   eligibility rule, not a parsing bug"*。

   → 与 §5(f) 的「max_tokens 太小 → `finish=length` 截断」同一现象，
   且它同样坚持**不把它说成模型能力**。

3. **它主张预算曲线必须联合声明 cap / realized cost / eligible
   candidates / stopping rule / selector**。
   → 可引为「本文要求披露 max_tokens 可行窗口」的制度性先例。

⚠️ 但差异要写清：它的 cap 是**成本会计选择**（strict vs advisory），
本文的 max_tokens 是**可行窗口可能为空集** —— qwen3.8-flash
阈值在 8000 以下、截断在 4000，**两侧封堵、无可行解**。
后者是比「选哪个停止规则」更强的不可测性主张。

### 11.6 对写作的直接影响

| 主张 | 是否可写 | 措辞约束 |
|---|---|---|
| 「首次发现 harness 与模型交互」 | ❌ 禁止 | 概念已被 SAGE / 2605.23950 / Self-Harness 承认 |
| 「首次估计 2605.23950 定义但未估计的 interaction 项」 | ✅ 可写 | 需注明是**最小实例**而非完整 3×3 估计 |
| 「首次把该效应钉到单个分隔符 token」 | ✅ 可写 | 检索未见占位，但措辞用「据我们所知」 |
| 「首次给出区分不生成/截断的机制签名」 | ✅ 可写 | 同上 |
| 「首次证明根因诊断会随别名漂移而过期」 | ⚠️ 待核 | 取决于 Same Prompt, Different Answer 的 scope |
| 「首次报告 max_tokens 可行窗口可为空集」 | ✅ 可写 | 2609.38699 做了预算会计，但未报空集 |
