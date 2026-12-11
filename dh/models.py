"""Model clients with one interface: chat(system, messages) -> Reply.

Every reply records tokens and an approximate dollar cost so the paper can
report cost next to every accuracy number.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

# List prices in USD per million tokens (input, output), checked Dec 2026.
# Confirm on each provider's pricing page before launch.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "gpt-6.1-sol": (2.00, 10.00),
}


@dataclass
class Reply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    stop: str = ""


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0

    def add(self, r: Reply) -> None:
        self.calls += 1
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.cost_usd += r.cost_usd
        self.seconds += r.seconds

    def merge(self, other: "Usage") -> None:
        for k in ("calls", "input_tokens", "output_tokens", "cost_usd", "seconds"):
            setattr(self, k, getattr(self, k) + getattr(other, k))


def _patient(call, transient: tuple, waits=(20, 60, 180)):
    """The SDKs already retry quickly; this adds a few long waits on top, so a short
    outage (5xx, overload, rate limit) does not throw away a half-finished harness run."""
    for w in waits:
        try:
            return call()
        except transient as e:  # noqa: PERF203
            status = getattr(e, "status_code", None)
            if status is not None and status < 500 and status != 429:
                raise
            time.sleep(w)
    return call()


def _cost(model: str, tin: int, tout: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (tin * pin + tout * pout) / 1e6


class Model:
    name: str = "base"

    def chat(self, system: str, messages: list[dict], max_tokens: int = 8000) -> Reply:
        raise NotImplementedError


class AnthropicModel(Model):
    """Claude via the Messages API. Thinking is adaptive (the default on the
    5.x models); effort is set explicitly so runs are reproducible."""

    def __init__(self, model: str, effort: str = "medium"):
        import anthropic

        self.name = model
        self.effort = effort
        self.client = anthropic.Anthropic(max_retries=6)

    def chat(self, system, messages, max_tokens=16000):
        t0 = time.time()
        import anthropic

        resp = _patient(lambda: self.client.messages.create(
            model=self.name,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            output_config={"effort": self.effort},
        ), (anthropic.APIStatusError, anthropic.APIConnectionError))
        # A refusal is scored as a wrong answer, not retried on another model,
        # so every number in the paper comes from the model it is labelled with.
        text = "" if resp.stop_reason == "refusal" else "".join(
            b.text for b in resp.content if b.type == "text"
        )
        u = resp.usage
        tin = u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
        cost = _cost(self.name, u.input_tokens + (u.cache_creation_input_tokens or 0), u.output_tokens)
        cost += (u.cache_read_input_tokens or 0) * PRICES.get(self.name, (0, 0))[0] * 0.1 / 1e6
        return Reply(text, tin, u.output_tokens, cost, time.time() - t0, resp.stop_reason or "")


class OpenAICompatModel(Model):
    """OpenAI API models, or any OpenAI-compatible server such as vLLM on RunPod
    (set base_url to http://<pod>:8000/v1). GPU cost for self-hosted models is
    tracked separately from GPU-hours, so cost_usd is 0 for them."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 temperature: float | None = None):
        from openai import OpenAI

        self.name = model
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                             max_retries=6)

    def chat(self, system, messages, max_tokens=32000):
        import openai

        t0 = time.time()
        kw = {}
        if self.temperature is not None:
            kw["temperature"] = self.temperature

        def call(limit):
            return _patient(lambda: self.client.chat.completions.create(
                model=self.name,
                messages=[{"role": "system", "content": system}] + messages,
                max_completion_tokens=limit,
                **kw,
            ), (openai.APIStatusError, openai.APIConnectionError))

        try:
            resp = call(max_tokens)
        except openai.BadRequestError as e:
            # Reasoning used the whole output limit. Try once with double the room; if it
            # still cannot finish, record an empty answer (scored wrong) and keep the run going.
            if "max_tokens" not in str(e) and "output limit" not in str(e):
                raise
            try:
                resp = call(max_tokens * 2)
            except openai.BadRequestError:
                return Reply("", 0, 0, 0.0, time.time() - t0, "length")
        ch = resp.choices[0]
        u = resp.usage
        tin, tout = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        return Reply(ch.message.content or "", tin, tout, _cost(self.name, tin, tout),
                     time.time() - t0, ch.finish_reason or "")


class MockModel(Model):
    """Scripted model for offline tests: returns replies from a list or a function."""

    def __init__(self, script):
        self.name = "mock"
        self.script = script
        self.calls: list[tuple[str, list[dict]]] = []

    def chat(self, system, messages, max_tokens=8000):
        self.calls.append((system, messages))
        if callable(self.script):
            text = self.script(system, messages)
        else:
            text = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
        return Reply(text, 10, 10, 0.0, 0.0, "end_turn")


def make_model(spec: str) -> Model:
    """spec examples: anthropic:claude-haiku-5-5, openai:gpt-6.1-sol,
    vllm:Qwen/Qwen3-8B@http://host:8000/v1"""
    kind, _, rest = spec.partition(":")
    if kind == "anthropic":
        name, _, effort = rest.partition("#")
        return AnthropicModel(name, effort or "medium")
    if kind == "openai":
        return OpenAICompatModel(rest)
    if kind == "vllm":
        name, _, url = rest.partition("@")
        return OpenAICompatModel(name, base_url=url or "http://localhost:8000/v1", api_key="EMPTY")
    raise ValueError(f"unknown model spec {spec!r}")
