"""Model clients with one interface: chat(system, messages) -> Reply.

Every reply records tokens and an approximate dollar cost so the paper can
report cost next to every accuracy number.
"""
from __future__ import annotations

import json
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
    tool_calls: list = field(default_factory=list)  # [(call_id, tool_name, argument string)]
    raw: object = None                              # provider-native assistant turn, replayed unchanged


# Conversation format shared by all providers:
#   {"role": "user", "content": str}
#   {"role": "assistant", "content": str, "raw": <Reply.raw or None>}
#   {"role": "tool", "results": [(call_id, tool_name, output)]}
# Each tool takes one string argument, so one schema covers every tool.
TOOL_SPECS = {
    "python": ("code", "Run a Python 3 program and return what it prints. Always print the values you need."),
    "search": ("query", "Search the document collection and return the top 5 passages."),
    "sql": ("query", "Run one read-only SQLite query on the task database and return the rows."),
    "run_tests": ("code", "Run the full function code against the examples given in the task."),
}


def _schema(tool: str) -> dict:
    arg, _ = TOOL_SPECS[tool]
    return {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg],
            "additionalProperties": False}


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
    native_tools: bool = True  # False -> the harness falls back to the <tool> text protocol

    def chat(self, system: str, messages: list[dict], max_tokens: int = 8000,
             tools: list[str] | None = None, allow_tools: bool = True) -> Reply:
        raise NotImplementedError


class AnthropicModel(Model):
    """Claude via the Messages API. Thinking is adaptive (the default on the
    5.x models); effort is set explicitly so runs are reproducible."""

    def __init__(self, model: str, effort: str = "medium"):
        import anthropic

        self.name = model
        self.effort = effort
        self.client = anthropic.Anthropic(max_retries=6)

    @staticmethod
    def _convert(messages):
        out = []
        for m in messages:
            if m["role"] == "tool":
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": cid, "content": res or "(no output)"}
                    for cid, _, res in m["results"]]})
            elif m["role"] == "assistant" and m.get("raw") is not None:
                out.append({"role": "assistant", "content": m["raw"]})  # keeps thinking and tool_use blocks
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def chat(self, system, messages, max_tokens=16000, tools=None, allow_tools=True):
        t0 = time.time()
        import anthropic

        kw = {}
        if tools:
            kw["tools"] = [{"name": t, "description": TOOL_SPECS[t][1], "input_schema": _schema(t)} for t in tools]
            if not allow_tools:
                kw["tool_choice"] = {"type": "none"}
        resp = _patient(lambda: self.client.messages.create(
            model=self.name,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=self._convert(messages),
            output_config={"effort": self.effort},
            **kw,
        ), (anthropic.APIStatusError, anthropic.APIConnectionError))
        # A refusal is scored as a wrong answer, not retried on another model,
        # so every number in the paper comes from the model it is labelled with.
        refused = resp.stop_reason == "refusal"
        text = "" if refused else "".join(b.text for b in resp.content if b.type == "text")
        calls = [] if refused else [
            (b.id, b.name, str(next(iter(b.input.values()), "")) if isinstance(b.input, dict) else str(b.input))
            for b in resp.content if b.type == "tool_use"]
        u = resp.usage
        tin = u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
        cost = _cost(self.name, u.input_tokens + (u.cache_creation_input_tokens or 0), u.output_tokens)
        cost += (u.cache_read_input_tokens or 0) * PRICES.get(self.name, (0, 0))[0] * 0.1 / 1e6
        return Reply(text, tin, u.output_tokens, cost, time.time() - t0, resp.stop_reason or "",
                     calls, None if refused else resp.content)


class OpenAICompatModel(Model):
    """OpenAI API models, or any OpenAI-compatible server such as vLLM on RunPod
    (set base_url to http://<pod>:8000/v1). GPU cost for self-hosted models is
    tracked separately from GPU-hours, so cost_usd is 0 for them."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 temperature: float | None = None, native_tools: bool = True, responses: bool = False,
                 max_out: int | None = None):
        from openai import OpenAI

        self.name = model
        self.native_tools = native_tools
        self.max_out = max_out      # cap on output tokens; 0 sends no cap, so the server uses all remaining context
        self.responses = responses  # OpenAI's own models: the Responses API (needed for tools with reasoning)
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                             max_retries=6)

    @staticmethod
    def _convert(system, messages):
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "tool":
                out += [{"role": "tool", "tool_call_id": cid, "content": res or "(no output)"}
                        for cid, _, res in m["results"]]
            elif m["role"] == "assistant" and m.get("raw") is not None:
                out.append(m["raw"])
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def _chat_responses(self, system, messages, max_tokens, tools, allow_tools):
        import openai

        t0 = time.time()
        inp = []
        for m in messages:
            if m["role"] == "tool":
                inp += [{"type": "function_call_output", "call_id": cid, "output": res or "(no output)"}
                        for cid, _, res in m["results"]]
            elif m["role"] == "assistant" and m.get("raw") is not None:
                inp += list(m["raw"])  # reasoning and function_call items, replayed unchanged
            else:
                inp.append({"role": m["role"], "content": m["content"]})
        kw = {}
        if tools:
            kw["tools"] = [{"type": "function", "name": t, "description": TOOL_SPECS[t][1],
                            "parameters": _schema(t), "strict": True} for t in tools]
            if not allow_tools:
                kw["tool_choice"] = "none"
        resp = _patient(lambda: self.client.responses.create(
            model=self.name, instructions=system, input=inp, max_output_tokens=max_tokens, **kw,
        ), (openai.APIStatusError, openai.APIConnectionError))
        calls = []
        for it in resp.output:
            if it.type == "function_call":
                try:
                    args = json.loads(it.arguments or "{}")
                    arg = str(next(iter(args.values()), "")) if isinstance(args, dict) else str(args)
                except json.JSONDecodeError:
                    arg = it.arguments or ""
                calls.append((it.call_id, it.name, arg))
        u = resp.usage
        tin, tout = (u.input_tokens, u.output_tokens) if u else (0, 0)
        return Reply(resp.output_text or "", tin, tout, _cost(self.name, tin, tout), time.time() - t0,
                     resp.status or "", calls, list(resp.output) if calls else None)

    def chat(self, system, messages, max_tokens=32000, tools=None, allow_tools=True):
        import openai

        if self.max_out:
            max_tokens = min(max_tokens, self.max_out)
        limit_kw = (lambda limit: {}) if self.max_out == 0 else (lambda limit: {"max_completion_tokens": limit})
        if self.responses:
            return self._chat_responses(system, messages, max_tokens, tools, allow_tools)
        t0 = time.time()
        kw = {}
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if tools and self.native_tools:
            kw["tools"] = [{"type": "function", "function": {
                "name": t, "description": TOOL_SPECS[t][1], "parameters": _schema(t)}} for t in tools]
            if not allow_tools:
                kw["tool_choice"] = "none"

        def call(limit):
            return _patient(lambda: self.client.chat.completions.create(
                model=self.name,
                messages=self._convert(system, messages),
                **limit_kw(limit),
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
        calls, raw = [], None
        for tc in ch.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                arg = str(next(iter(args.values()), "")) if isinstance(args, dict) else str(args)
            except json.JSONDecodeError:
                arg = tc.function.arguments or ""
            calls.append((tc.id, tc.function.name, arg))
        if calls:
            raw = {"role": "assistant", "content": ch.message.content or "", "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                for tc in ch.message.tool_calls]}
        return Reply(ch.message.content or "", tin, tout, _cost(self.name, tin, tout),
                     time.time() - t0, ch.finish_reason or "", calls, raw)


class MockModel(Model):
    """Scripted model for offline tests: returns replies from a list or a function."""

    def __init__(self, script, native_tools: bool = False):
        self.name = "mock"
        self.script = script
        self.native_tools = native_tools
        self.calls: list[tuple[str, list[dict]]] = []

    def chat(self, system, messages, max_tokens=8000, tools=None, allow_tools=True):
        self.calls.append((system, messages))
        if callable(self.script):
            out = self.script(system, messages)
        else:
            out = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
        if isinstance(out, tuple):  # ("python", "print(1)") scripts a native tool call
            cid = f"call{len(self.calls)}"
            return Reply("", 10, 10, 0.0, 0.0, "tool_use", [(cid, out[0], out[1])], {"mock": cid})
        return Reply(out, 10, 10, 0.0, 0.0, "end_turn")


def make_model(spec: str) -> Model:
    """spec examples: anthropic:claude-haiku-5-5, openai:gpt-6.1-sol,
    vllm:Qwen/Qwen3-8B@http://host:8000/v1 (add #text if the server was started without
    tool-call parsing; the harness then uses a plain-text tool protocol)"""
    kind, _, rest = spec.partition(":")
    if kind == "anthropic":
        name, _, effort = rest.partition("#")
        return AnthropicModel(name, effort or "medium")
    if kind == "openai":
        return OpenAICompatModel(rest, responses=True)
    if kind == "vllm":
        rest, _, mode = rest.partition("#")
        name, _, url = rest.partition("@")
        return OpenAICompatModel(name, base_url=url or "http://localhost:8000/v1", api_key="EMPTY",
                                 native_tools=mode != "text", max_out=0)
    raise ValueError(f"unknown model spec {spec!r}")
