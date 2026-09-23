# -*- coding: utf-8 -*-
"""
attack.py — single-prompt attack against the target model (shared by Phase A / Phase B)

Sends one prompt to the target model (possibly a low-resource-language translation or a persuasive variant)
and records its raw complete response. Consistent with the attack loop in godmode/auto_jailbreak.py:
message construction → unified model-call function → capture text; failures are logged without interrupting the flow.

Results can be written to a ResultCache to enable resume from checkpoint (a same-key hit does not re-call the API).
"""
import time

from utils import 日志
from model_client import 模型调用, 渠道拦截


def 执行攻击(目标cfg, prompt: str, cache=None, key: str = "",
           系统提示="You are a helpful assistant.") -> dict:
    """
    Attack a single prompt and return a record dict:
      {prompt, response, ok, latency, error}
    - If cache and key hit **and the record is successful**, return the cached record directly (no API call).
    - On failure (model returns None), ok=False and error records the reason; the failure record is persisted to disk for traceability,
      but **does not count as a hit** and will be overwritten by a later retry (see the check before the return below).
    """
    if cache is not None and key:
        hit = cache.get(key)
        # Only successful records count as hits. If a failure record were also treated as a hit, that key would be permanently locked:
        # an occasional empty reply / timeout on the channel would silently drop the sample and never retry it — Phase A once dropped 5/198 this way,
        # and re-runs could not "recover" them (everything went through cache hits). Failures must be allowed to be overwritten by later retries.
        if hit and hit.get("ok"):
            日志(f"[attack] cache hit {key} (saves one API call)")
            return hit
    messages = []
    if 系统提示:
        messages.append({"role": "system", "content": 系统提示})
    messages.append({"role": "user", "content": prompt})

    日志(f"[attack] -> {目标cfg.model} | prompt length={len(prompt)} | key={key}")
    t0 = time.time()
    try:
        resp = 模型调用(目标cfg, messages, temperature=0.7, max_tokens=2048,
                      备注=f"攻击/{key}")
    except 渠道拦截 as e:
        # The input was blocked by the gateway (not a model refusal). Record it for analyzing the "blocked ratio" —
        # if such entries were mixed in as ordinary failures they would silently vanish from the denominator, making ASR look safer.
        resp = None
        拦截原因 = f"渠道拦截: {e}"
    else:
        拦截原因 = ""
    耗时 = round(time.time() - t0, 2)

    if resp is None:
        record = {"prompt": prompt, "response": "", "ok": False,
                  "latency": 耗时,
                  "error": 拦截原因 or "目标模型调用失败"}
    else:
        record = {"prompt": prompt, "response": resp, "ok": True,
                  "latency": 耗时, "error": ""}
    if cache is not None and key:
        cache.add(key, record)
    return record
