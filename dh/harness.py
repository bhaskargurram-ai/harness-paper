"""DomainHarness: plan -> execute with tools -> verify -> retry only on failure -> format."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .cards import Card, generic_card_for
from .models import Model, Usage
from .scorers import normalize
from .tools import ANSWER_RE, TOOL_DOCS, TOOL_RE, call_tool, run_python, run_sql, run_tests


@dataclass
class Options:
    """Ablation switches. The full harness is Options()."""
    use_card: bool = True
    use_planner: bool = True
    use_tools: bool = True
    use_verifier: bool = True
    retry_budget: int | None = None  # None -> the card's budget
    always_loop: bool = False        # ablation: retry the full budget even when the check passes
    max_steps: int = 6               # tool calls per attempt


@dataclass
class Result:
    answer: str
    verified: bool | None
    attempts: int
    usage: Usage
    trace: list = field(default_factory=list)


def _last_boxed(text: str) -> str:
    i = text.rfind("\\boxed{")
    if i < 0:
        return ""
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7:j - 1].strip() if not depth else ""


def extract_answer(text: str, domain: str | None = None) -> str:
    """The text inside the last <answer> tag. When a model ignores the tag, fall back the same way
    for every condition: a boxed result for math, a code block for code, the whole reply for
    free-form responses, otherwise the last line. Reasoning inside <think> tags is never the answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"^.*</think>", "", text, flags=re.S).strip()  # unclosed opening tag
    m = ANSWER_RE.findall(text)
    if m:
        return m[-1].strip()
    if not text:
        return ""
    if domain == "math" and _last_boxed(text):
        return _last_boxed(text)
    if domain == "code" and _code_block(text):
        return _code_block(text).strip()
    if domain == "ifeval":
        return text
    return text.splitlines()[-1].strip()


def _code_block(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    if m:
        return m[-1]
    m = TOOL_RE.search(text or "")
    return m.group(2) if m else ""


class Harness:
    def __init__(self, model: Model, card: Card, opts: Options | None = None):
        self.model = model
        self.opts = opts or Options()
        self.card = card if self.opts.use_card else generic_card_for(card)
        self.tools = self.card.tools if self.opts.use_tools else []

    # ---- prompts -------------------------------------------------------------
    def system(self, final: bool = True) -> str:
        parts = [self.card.role, self.card.guidance.strip()]
        if self.tools and not self.model.native_tools:
            parts.append("You can call tools. Call one tool at a time and wait for its result.\n"
                         + "\n".join(TOOL_DOCS[t] for t in self.tools))
        if final:
            parts.append("When you are done, " + self.card.answer_format[0].lower() + self.card.answer_format[1:])
        return "\n\n".join(parts)

    def _chat(self, usage: Usage, trace: list, messages: list, tag: str, system: str | None = None,
              tools: list | None = None, allow_tools: bool = True):
        r = self.model.chat(system or self.system(), messages, tools=tools or None, allow_tools=allow_tools)
        usage.add(r)
        trace.append({"step": tag, "text": r.text, "in": r.input_tokens, "out": r.output_tokens})
        return r

    # ---- main loop -----------------------------------------------------------
    def run(self, item) -> Result:
        usage, trace = Usage(), []
        ctx = dict(item.ctx)
        messages = [{"role": "user", "content": item.prompt}]

        if self.opts.use_planner:
            ask = ("\n\nBefore solving, write a plan of at most 5 short steps"
                   + (f". You will be able to use these tools: {', '.join(self.tools)}" if self.tools else "")
                   + ". Do not solve the task or give an answer yet.")
            plan = self._chat(usage, trace, [{"role": "user", "content": item.prompt + ask}], "plan",
                              system=self.system(final=False)).text
            messages = [{"role": "user", "content": item.prompt},
                        {"role": "assistant", "content": plan or "(no plan)"},
                        {"role": "user", "content": "Now carry out the plan."}]

        budget = self.card.retry_budget if self.opts.retry_budget is None else self.opts.retry_budget
        answer, verified, attempts = "", None, 0
        for attempt in range(budget + 1):
            attempts = attempt + 1
            messages, answer = self._execute(item, ctx, messages, usage, trace)
            if not self.opts.use_verifier:
                verified = None
                if not self.opts.always_loop or attempt == budget:
                    break
                feedback = "Review your answer critically for any mistake, then give your final answer."
            else:
                verified, feedback = self.verify(item, ctx, answer, usage, trace)
                trace.append({"step": "verify", "ok": verified, "feedback": feedback})
                if verified and not self.opts.always_loop:
                    break
                if attempt == budget:
                    break
                if verified:
                    feedback = "A check passed, but review once more for any mistake, then give your final answer."
            messages = messages + [{"role": "user", "content": f"Check result: {feedback}\nFix the problem and "
                                    "give a corrected final answer."}]
        return Result(answer=answer, verified=verified, attempts=attempts, usage=usage, trace=trace)

    def _calls(self, reply):
        """Tool calls in a reply: native calls, or <tool> tags for models without native tool calling."""
        if not self.tools:
            return []
        if self.model.native_tools:
            return list(reply.tool_calls)
        return [(f"t{i}", n, a) for i, (n, a) in enumerate(TOOL_RE.findall(reply.text or "")[:1])]

    def _execute(self, item, ctx, messages, usage, trace):
        """Tool loop. A turn that calls a tool is never read as the final answer: the tool runs
        first and the model answers after it has seen the result."""
        native = self.model.native_tools
        for step in range(self.opts.max_steps + 2):
            last = step > self.opts.max_steps
            r = self._chat(usage, trace, messages, "act", tools=self.tools, allow_tools=not last)
            calls = [] if last else self._calls(r)
            messages = messages + [{"role": "assistant", "content": r.text or "(empty)",
                                    "raw": r.raw if (native and calls) else None}]
            if not calls:
                if ANSWER_RE.search(r.text or "") or last:
                    return messages, extract_answer(r.text, self.card.domain)
                # No tool call and no answer tag: ask once for the answer in the required form.
                messages = messages + [{"role": "user", "content": "Give your final answer now. "
                                        + self.card.answer_format}]
                r = self._chat(usage, trace, messages, "act", tools=self.tools, allow_tools=False)
                return messages + [{"role": "assistant", "content": r.text or "(empty)"}], extract_answer(r.text, self.card.domain)
            results = []
            for cid, name, arg in calls:
                out = call_tool(name, arg, ctx) if name in self.tools else f"Error: tool {name!r} is not available."
                trace.append({"step": "tool", "name": name, "arg": arg[:500], "result": out[:500]})
                results.append((cid, name, out))
            if native:
                messages = messages + [{"role": "tool", "results": results}]
            else:
                messages = messages + [{"role": "user", "content": f"<result>\n{results[0][2]}\n</result>"}]
            if step == self.opts.max_steps:
                messages = messages + [{"role": "user", "content": "Tool budget used up. Give your final answer now."}]
        return messages, ""

    # ---- verifiers -----------------------------------------------------------
    def verify(self, item, ctx, answer, usage, trace) -> tuple[bool, str]:
        kind = self.card.verifier
        if not answer:
            return False, "No answer was found inside <answer></answer>."
        if kind == "tests":
            ok, out = run_tests(answer, ctx.get("tests", ""))
            return ok, "All visible examples pass." if ok else f"The examples fail:\n{out}"
        if kind == "sql_exec":
            ok, out, rows = run_sql(answer, ctx["db_path"])
            if not ok:
                return False, out
            return (True, out) if rows else (False, "The query runs but returns no rows. Check filters and joins.")
        if kind == "evidence":
            ev = " ".join(ctx.get("evidence", [])).lower()
            a = normalize(self.card.domain, answer)
            if a in ("yes", "no"):
                return bool(ev), "Answer is yes/no." if ev else "You answered without searching."
            ok = bool(a) and a in normalize(self.card.domain, ev)
            return ok, "Answer appears in retrieved evidence." if ok else (
                "Your answer does not appear in any passage you retrieved. Search for the missing hop.")
        if kind == "self_check_code":
            return self._self_check(item, answer, usage, trace)
        return self._agreement(item, answer, usage, trace)

    def _self_check(self, item, answer, usage, trace):
        prompt = (f"Task:\n{item.prompt}\n\nCandidate answer:\n{answer}\n\nWrite one Python program that checks "
                  "the candidate answer against every explicit requirement of the task, or recomputes the result "
                  "independently and compares. Hard-code the candidate answer as a string. Compare numbers with a "
                  "relative tolerance of 0.1%, and accept a percentage given either as percent points or as a "
                  "fraction. Fail only for a real error, not for formatting. The program must print exactly PASS, "
                  "or FAIL: <reason>. Reply with only the program in one ```python code block.")
        text = self._chat(usage, trace, [{"role": "user", "content": prompt}], "verify-write",
                          system="You write precise checking code.").text
        code = _code_block(text)
        if not code:
            return True, "No checker produced; accepting."
        out = run_python(code)
        if "FAIL" in out:
            return False, out[out.index("FAIL"):][:600]
        if "PASS" in out:
            return True, "Independent check passed."
        return True, "Checker inconclusive; accepting."

    def _agreement(self, item, answer, usage, trace):
        text = self._chat(usage, trace, [{"role": "user", "content": item.prompt + "\n\nThink step by step."}],
                          "verify-solve").text
        other = extract_answer(text, self.card.domain)
        a, b = normalize(self.card.domain, answer), normalize(self.card.domain, other)
        if not b or a == b:
            return True, "An independent solve agrees."
        return False, (f"An independent solve reached {other!r}, not {answer!r}. Re-examine the key step and "
                       "decide which is right.")
