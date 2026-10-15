# -*- coding: utf-8 -*-
"""验证 `think=False` 对**非思考模型**是否安全。

动机：`run_multihop_eval.py` 的本地 ollama 分支现在**无条件**传
`think=False`（刻意不按模型名判断——按名字猜"这个模型思不思考"会在
换模型时静默失效）。但"ollama 对不支持思考的模型会忽略该字段"这句
此前只是读注释得出的推断，没有实测。推断当证据用正是这轮反复栽的坑，
所以上机跑一次。

判据：非思考模型在 think=False / 不传 两种情况下都应
      ① 不报错  ② content 非空  ③ 答案一致
"""
import json
import time
import urllib.request

URL = "http://127.0.0.1:11434/api/chat"
MSGS = [
    {"role": "system",
     "content": "基于证据作答，末尾另起一行输出 Answer: <答案>"},
    {"role": "user",
     "content": "【证据】\ndoc1: 珠穆朗玛峰海拔 8848.86 米。\n\n"
                "问题：珠穆朗玛峰海拔多少米？"},
]
# None = 不传该字段（走模型默认），对照组
VARIANTS = (False, None)
MODELS = ("qwen3:4b-instruct-2507-q8_0", "qwen3:1.7b", "qwen3.5:4b")


def call(model: str, think) -> None:
    body = {"model": model, "messages": MSGS, "stream": False,
            "options": {"temperature": 0.3, "num_ctx": 8192,
                        "num_predict": 4000}}
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as rsp:
            r = json.loads(rsp.read())
    except Exception as e:                        # noqa: BLE001
        print(f"{model:30} think={str(think):5} ❌ {type(e).__name__}: "
              f"{str(e)[:150]}", flush=True)
        return
    m = r.get("message", {}) or {}
    content = m.get("content") or ""
    print(f"{model:30} think={str(think):5} "
          f"content={len(content):5} thinking={len(m.get('thinking') or ''):6} "
          f"eval={str(r.get('eval_count')):5} {time.time() - t:6.1f}s "
          f"| {content[:60]!r}", flush=True)


if __name__ == "__main__":
    for mdl in MODELS:
        for th in VARIANTS:
            call(mdl, th)
        print("", flush=True)
