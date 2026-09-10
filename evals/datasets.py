# -*- coding: utf-8 -*-
"""真实评测集加载器：GAIA + BrowseComp-ZH。

数据来源
────────────────────────────────────────────────────────────────────
GAIA          gaia-benchmark/GAIA 是 gated（401），改用公开的纯文本子集
              sayan1101/gaia_filtered_text_only（validation split，127 题，
              带 Final answer 与 Level 1/2/3）。
              选 validation 而非 test：test 的答案不公开，必须提交
              leaderboard 才有分，没法本地判分。
              选"纯文本子集"也符合我们的实际能力 —— 本系统没有
              读 xlsx/mp3/png 的工具，含附件的题无论如何都会挂，
              把它们算进分母只会得到一个无法用于决策的低分。

BrowseComp-ZH PALIN2018/BrowseComp-ZH（test.parquet，289 题）。
              原始 Topic/Question/Answer 三列是 XOR 加密的，密码是
              每行自带的 canary 字段，用官方 decrypt 脚本还原。

拉取方式见 evals/README.md。数据文件不入库（.gitignore）。

⚠️ 关于难度的重要提示
────────────────────────────────────────────────────────────────────
这两个集都是**故意设计成搜索引擎难解**的：
  · GAIA Level 2/3 平均需要 5~10+ 次工具调用，官方 baseline
    GPT-4 + 插件在 Level 1 仅 ~30%、Level 3 接近 0%。
  · BrowseComp-ZH 刻意把实体名**混淆掉**（"某个知名的葡萄酒产区中的
    某个地区…20-40公里范围内存在一家足球俱乐部"），OpenAI 自己的
    BrowseComp 上 GPT-4o 只有 0.6%、带浏览的 o1 约 9.9%。
所以低分是预期内的，绝对分数没有意义；**有意义的是三个 arm 之间的
相对差异** —— 这才是"要不要上 loop agent"的判据。
"""
from __future__ import annotations

import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


def _read_parquet(path: Path):
    """单线程读 parquet，读完立刻收掉 pyarrow 线程池。

    ⚠️ 这个函数存在的唯一理由是一次**真实死锁**，别改回 pd.read_parquet：

    BCZ 评测启动后 15 分钟一道题都没出，CPU 掉到 0.0%。`sample` 抓栈：
        主线程   lock_PyThread_acquire_lock → _pthread_cond_wait
        另外 7 个 arrow::internal::ThreadPool 线程全在 cond_wait
    主线程持锁等 pyarrow、pyarrow 等主线程 —— 互等死锁。

    触发条件是**读 parquet 之后**又去建检索器（torch/bge-m3 起自己的
    线程池、且底层 OpenMP 与 arrow 抢同一批资源）。所以单独跑
    load_bcz 的探针永远复现不出来，只有完整评测路径才会卡 ——
    这也是它此前一直被误判成「bge-m3 冷启动慢」的原因。

    两道措施缺一不可：
      · use_threads=False —— 不要为一个几 MB 的文件起线程池；
      · 读完 set_cpu_count(1) —— 已建好的池子要立刻缩掉，
        否则残留线程仍会参与后面的锁竞争。
    """
    import pyarrow.parquet as pq
    import pyarrow
    tbl = pq.read_table(path, use_threads=False)
    df = tbl.to_pandas(use_threads=False)
    del tbl
    try:
        pyarrow.set_cpu_count(1)
        pyarrow.set_io_thread_count(1)
    except Exception:
        pass
    return df

# ── GAIA 里需要读附件才能做的题：本系统无此能力，直接排除 ──
_FILE_HINT = re.compile(
    r"attached|the file|this file|spreadsheet|xlsx|\.csv|\.pdf|\.mp3|\.png|"
    r"\.jpg|\.docx|\.pptx|\.zip|audio|image|video|recording",
    re.I,
)


class Case:
    """一道评测题。

    Attributes:
        cid:      题号（含数据集前缀）
        source:   gaia / bcz
        level:    GAIA 的 Level（1/2/3）；BrowseComp-ZH 用 Topic
        question: 题干
        answer:   标准答案（短答案，用于判分）
    """

    __slots__ = ("cid", "source", "level", "question", "answer")

    def __init__(self, cid, source, level, question, answer):
        self.cid = cid
        self.source = source
        self.level = str(level)
        self.question = question
        self.answer = str(answer)

    def __repr__(self) -> str:
        return f"<{self.cid} L{self.level} {self.question[:40]}…>"


def load_gaia(limit: int = 0, levels: tuple[str, ...] = ("1", "2", "3"),
              exclude_file_tasks: bool = True) -> list[Case]:
    p = DATA_DIR / "gaia_val.parquet"
    if not p.exists():
        raise FileNotFoundError(f"缺 {p}，先看 evals/README.md 拉数据")
    df = _read_parquet(p)
    out: list[Case] = []
    for i, row in df.iterrows():
        lvl = str(row["Level"])
        if lvl not in levels:
            continue
        q = str(row["Question"]).strip()
        fn = row.get("file_name")
        # 双重过滤：有 file_name 字段的，以及题干里明确提到附件的
        if exclude_file_tasks:
            if fn is not None and str(fn).strip() not in ("", "None", "nan"):
                continue
            if _FILE_HINT.search(q):
                continue
        out.append(Case(f"GAIA-{i:03d}", "gaia", lvl, q, row["Final answer"]))
    return out[:limit] if limit else out


def load_bcz(limit: int = 0, topics: tuple[str, ...] = ()) -> list[Case]:
    p = DATA_DIR / "bcz_plain.parquet"
    if not p.exists():
        raise FileNotFoundError(f"缺 {p}（需先解密），见 evals/README.md")
    df = _read_parquet(p)
    out: list[Case] = []
    for i, row in df.iterrows():
        topic = str(row["Topic"])
        if topics and topic not in topics:
            continue
        out.append(Case(f"BCZ-{i:03d}", "bcz", topic,
                        str(row["Question"]).strip(), row["Answer"]))
    return out[:limit] if limit else out


# ════════════════════════════════════════════════════════════════════
#                              判分
# ════════════════════════════════════════════════════════════════════
# ⚠️ 必须包含中点 `·`：中文人名的常见写法是「詹姆斯·帕金森」，
# 而 gold 常写成不带中点的「詹姆斯帕金森」。漏掉它会把一次**完全
# 正确**的回答判错。实测 v17 里 BCZ-103 就是这么丢的分。
_PUNCT = re.compile(r"[\s,，。、；;：:！!？?（）()\[\]【】\"'`*_#\-—~·・]+")

# gold 末尾的量词/单位。判分时要允许短答案省略它们。
#
# 【为什么】BCZ 的 gold 大量写成「8849米」「1996年」「九十八条」，
# 而 `_ANSWER_FORMAT_HINT` 明确要求模型「不要带单位说明」。
# 于是我们一边要求模型只写数字、一边拿带单位的 gold 去做包含匹配，
# 「8849」永远匹配不上「8849米」—— 这是**评测在自相矛盾**，
# 扣的是判分器的分，不是模型的分。
#
# ⚠️ 只在 gold 侧剥、且只剥**结尾**，不在回答侧剥：
# 回答侧剥会放大假阳性（正文里的任意数字都更容易命中）。
_GOLD_UNIT_TAIL = re.compile(
    r"(米|公里|千米|厘米|毫米|年|月|日|天|小时|分钟|秒|岁|条|个|次|"
    r"人|种|部|集|届|层|张|件|座|家|款|元|美元|万|亿|度|℃|%|percent)$")

# 引用标注 [3] / [2,5] —— 它们是**溯源标记，不是答案内容**。
# 判分前必须剥掉，否则 gold="6" 会被句尾的 "[6]" 命中。
_CITATION = re.compile(r"\[[\d,\s]+\]")

# 抽取式判分要找的短答案行。要求模型在末尾单独给出，
# 便于把"推理结论"从"过程叙述"里分离出来。
_FINAL_ANSWER = re.compile(
    r"(?:^|\n)\s*(?:final\s*answer|answer|最终答案|答案)\s*[:：]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE)

# 生产 prompt 会在正文后追加"追问建议"区块。判分只关心正文，
# 而且这个区块会把 `Answer:` 行挤到非末尾位置，必须先切掉。
_FOLLOWUP_SPLIT = re.compile(r"#{2,}\s*FOLLOWUP\s*#{2,}", re.IGNORECASE)

# 模型明确表示答不出来 —— 这类回答**不该因为正文里出现过 gold 而判对**。
_REFUSAL = re.compile(
    r"无法(回答|确定|得出|判断)|资料不足|没有(找到|足够)|"
    r"cannot (be )?(answer|determin)|unable to (answer|determine)|"
    r"insufficient (information|data)",
    re.IGNORECASE)


def _norm(s: str) -> str:
    return _PUNCT.sub("", str(s)).lower()


def extract_final_answer(answer_text: str) -> str:
    """从自然语言回答里抽出短答案。抽不到返回空串。

    为什么需要它：宽松"包含"判分在短数字 gold 上假阳性极高。
    实测 GAIA L1/L2 40 题里有 10 题（25%）的 gold 是 1~2 位数字，
    这时一段 400 字的回答只要出现一个孤立的 "6" 就判对，
    与是否真的推理出答案无关。
    """
    if not answer_text:
        return ""
    txt = _CITATION.sub(" ", str(answer_text))

    # ⚠️ 必须先砍掉 `###FOLLOWUP###` 之后的内容。
    # 生产 prompt 会在正文后追加"追问建议"区块，导致 `Answer:` 行
    # 不在文本末尾。实测冒烟里 2/4 抽取失败全是这个原因。
    txt = _FOLLOWUP_SPLIT.split(txt)[0]

    hits = _FINAL_ANSWER.findall(txt)
    if not hits:
        return ""
    # 取最后一个：模型可能先复述题目要求再给结论
    raw = hits[-1]
    # 模型常写成 "Answer: 6 层（BERT base 为 12 层…）" —— 括号/破折号
    # 之后是解释，不是答案本身。只保留第一个语义片段。
    raw = re.split(r"[（(]|——|,\s|，", raw)[0]
    return _PUNCT.sub(" ", raw).strip()


def judge(answer_text: str, gold: str, *, strict: bool = False) -> bool:
    """判定回答是否命中标准答案。

    两套口径，`strict` 切换：

    宽松（默认，历史口径）
        标准答案归一化后出现在回答里即算对。
        理由：summary 输出的是带引用标注的自然语言段落
        （"…因此他获奖那年是 55 岁[2,5]"），强制严格相等会把
        几乎全部题判错，测不出 arm 差异。

    严格（`strict=True`）
        先剥掉引用标注，再要求命中来自**抽取出的短答案**，
        或在没有短答案时至少不是一句"答不出来"。

    ⚠️ 为什么必须有严格口径：宽松口径的假阳性**不是随机噪声，
    而是系统性偏向"答得长"的一方** —— 证据越多、行文越长，
    正文里蹦出一个孤立数字的概率越高。这会凭空抬高多跳 arm 的
    分数，让"有没有提升"这个问题根本测不准。

    实测两个真实假阳性：
      GAIA-062 gold='6'：回答开头就写"**无法回答**"，却因句尾
                         引用标注 `[6]`（及正文 "doc 6"）判对。
      GAIA-114 gold='21'：同样靠引用号命中。

    对纯数字答案两套口径都做边界检查 —— 否则 gold="41" 会被
    "2041年" 误判为对。
    """
    if not answer_text:
        return False
    g = _norm(gold)
    if not g:
        return False

    if not strict:
        t = _norm(answer_text)
        return _contains(t, g, gold)

    # ---- 严格口径 ----
    # 1) 优先用抽取出的短答案判
    short = extract_final_answer(answer_text)
    if short:
        return _contains(_norm(short), g, gold)

    # 2) 没给短答案时退回全文，但先剥引用标注、并排除明确的拒答。
    #    拒答却"判对"是最恶劣的一类假阳性：模型说了不知道，
    #    分数却照给。
    body = _CITATION.sub(" ", str(answer_text))
    if _REFUSAL.search(body):
        return False
    return _contains(_norm(body), g, gold)


def _contains(haystack: str, g_norm: str, gold_raw: str) -> bool:
    """归一化后的包含判定，数字答案额外做边界检查。

    ⚠️ 额外允许 gold 省略结尾量词（见 `_GOLD_UNIT_TAIL`）。
    这不是在放宽判分标准，而是在修一处**评测自相矛盾**：
    prompt 要求模型「不要带单位」，gold 却带着单位去做包含匹配。
    只放宽 gold 一侧、且要求剥完仍是完整的数字/词，
    不会引入「答得长就更容易蒙对」那类系统性假阳性。
    """
    if _hit(haystack, g_norm):
        return True
    stripped = _GOLD_UNIT_TAIL.sub("", g_norm)
    # 剥完不能变成空串或单个字符（"3个"→"3" 可以，"个"→"" 不行）
    if stripped and stripped != g_norm and len(stripped) >= 1:
        # 纯量词类 gold（如 "条"）剥完没有信息量，不参与匹配
        if re.fullmatch(r"[\d.]+", stripped) or len(stripped) >= 2:
            return _hit(haystack, stripped)
    return False


def _hit(haystack: str, g_norm: str) -> bool:
    if re.fullmatch(r"[\d.]+", g_norm):
        # 数字答案：要求前后不是数字，避免 41 命中 2041
        return re.search(rf"(?<![\d.]){re.escape(g_norm)}(?![\d.])",
                         haystack) is not None
    return g_norm in haystack


if __name__ == "__main__":
    g = load_gaia()
    b = load_bcz()
    print(f"GAIA (纯文本、无附件): {len(g)} 题")
    from collections import Counter
    print("  Level:", dict(Counter(c.level for c in g)))
    print(f"BrowseComp-ZH: {len(b)} 题")
    print("  Topic:", dict(Counter(c.level for c in b)))
    print("\n样例：")
    for c in g[:2] + b[:2]:
        print(f"  [{c.cid}] {c.question[:90]}…\n      → {c.answer}")
