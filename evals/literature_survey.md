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
- [ ] 核查 2603.10044 full text 的 bootstrap/NNH 具体实现（已读至 60k 截断）
- [ ] 核查 2610.16067 §6 threats to validity 全文，对标其适用范围声明措辞
- [x] 确认 2605.23950 附录 C 的具体 ε 取值与我们的 p 档的可比性，在 Discussion 明确说明异同
      → 其 ε∈{0.01,0.05,0.10} 是**数值乘性噪声** N(1,ε²)，只扰动 tool output 里的
        数字，文本与错误码保持不变；我们的 p∈{0.01,0.02,0.05} 是**工具调用失败率**
        （empty / garbage / truncated）。量纲不同不可直接比，但档位区间重叠，
        Discussion 中说明「我们换成了语义更强的故障类型」。
      → 另两项确认：该协议**至今未执行**（原文 "has not been run"）；
        其 Table 2 **未按难度分层**（difficulty 仅用于 seed=42 的抽样构造，
        保持 39/52/8/1 配比），这一点反过来支持本文「聚合掩盖分层」的主张。
- [ ] GAIA 官方是否有独立的 harness 规范或可重复性研究
