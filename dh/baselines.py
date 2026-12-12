"""Baselines. All share the card's answer format so answers are extracted the same way,
but none get the card's role or guidance, tools (except ReAct), planner or verifier."""
from __future__ import annotations

import collections

from .cards import Card
from .harness import Harness, Options, Result, extract_answer
from .models import Model, Usage
from .scorers import normalize

PLAIN_SYS = "Answer the task. {fmt}"


def _one(model: Model, card: Card, prompt: str, usage: Usage, trace: list, tag: str) -> str:
    r = model.chat(PLAIN_SYS.format(fmt=card.answer_format), [{"role": "user", "content": prompt}])
    usage.add(r)
    trace.append({"step": tag, "text": r.text, "in": r.input_tokens, "out": r.output_tokens})
    return r.text


def plain(model, card, item) -> Result:
    u, t = Usage(), []
    text = _one(model, card, item.prompt + "\n\nGive only the final answer.", u, t, "plain")
    return Result(extract_answer(text, card.domain), None, 1, u, t)


def cot(model, card, item) -> Result:
    u, t = Usage(), []
    text = _one(model, card, item.prompt + "\n\nThink step by step, then give the final answer.", u, t, "cot")
    return Result(extract_answer(text, card.domain), None, 1, u, t)


def self_consistency(model, card, item, k: int) -> Result:
    u, t, answers = Usage(), [], []
    for i in range(k):
        text = _one(model, card, item.prompt + "\n\nThink step by step, then give the final answer.", u, t, f"sc{i}")
        answers.append(extract_answer(text, card.domain))
    keys = [normalize(card.domain, a) for a in answers]
    top = collections.Counter(k_ for k_ in keys if k_).most_common(1)
    pick = answers[keys.index(top[0][0])] if top else (answers[0] if answers else "")
    return Result(pick, None, k, u, t)


def react(model, card, item) -> Result:
    """Generic tool-using agent: same tools, no domain card, planner or verifier."""
    return Harness(model, card, Options(use_card=False, use_planner=False, use_verifier=False,
                                        retry_budget=0, strategy="plan_act")).run(item)


def self_refine(model, card, item, rounds: int = 2) -> Result:
    u, t = Usage(), []
    msgs = [{"role": "user", "content": item.prompt + "\n\nThink step by step, then give the final answer."}]
    sys = PLAIN_SYS.format(fmt=card.answer_format)
    text = ""
    for i in range(rounds + 1):
        r = model.chat(sys, msgs)
        u.add(r)
        t.append({"step": f"refine{i}", "text": r.text, "in": r.input_tokens, "out": r.output_tokens})
        text = r.text
        msgs = msgs + [{"role": "assistant", "content": text or "(empty)"},
                       {"role": "user", "content": "Critique your answer for errors. If you find any, give a "
                        "corrected final answer; otherwise repeat your final answer."}]
    return Result(extract_answer(text, card.domain), None, rounds + 1, u, t)


def hybrid(cheap: Model, strong: Model, card, item, opts: Options | None = None) -> Result:
    """Cheap model runs the full harness; only items whose final check still fails
    go to the strong model once, with the failed answer and the check's message."""
    first = Harness(cheap, card, opts).run(item)
    if first.verified is not False:
        first.trace.append({"step": "hybrid", "escalated": False})
        return first
    fb = next((s["feedback"] for s in reversed(first.trace) if s.get("step") == "verify"), "")
    esc = type(item)(**{**item.__dict__, "prompt": item.prompt + (
        f"\n\nA previous attempt answered:\n{first.answer}\nIt failed this check: {fb}")})
    second = Harness(strong, card, Options(retry_budget=1)).run(esc)
    usage = Usage()
    usage.merge(first.usage)
    usage.merge(second.usage)
    trace = first.trace + [{"step": "hybrid", "escalated": True}] + second.trace
    return Result(second.answer, second.verified, first.attempts + second.attempts, usage, trace)
