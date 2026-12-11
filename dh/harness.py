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


def extract_answer(text: str) -> str:
    m = ANSWER_RE.findall(text or "")
    if m:
        return m[-1].strip()
    return (text or "").strip().splitlines()[-1].strip() if (text or "").strip() else ""


class Harness:
    def __init__(self, model: Model, card: Card, opts: Options | None = None):
        self.model = model
        self.opts = opts or Options()
        self.card = card if self.opts.use_card else generic_card_for(card)
        self.tools = self.card.tools if self.opts.use_tools else []

    # ---- prompts -------------------------------------------------------------
    def system(self) -> str:
        parts = [self.card.role, self.card.guidance.strip()]
        if self.tools:
            parts.append("You can call tools. Call one tool at a time and wait for its result.\n"
                         + "\n".join(TOOL_DOCS[t] for t in self.tools))
        parts.append(self.card.answer_format)
        return "\n\n".join(parts)

    def _chat(self, usage: Usage, trace: list, messages: list, tag: str, system: str | None = None) -> str:
        r = self.model.chat(system or self.system(), messages)
        usage.add(r)
        trace.append({"step": tag, "text": r.text, "in": r.input_tokens, "out": r.output_tokens})
        return r.text

    # ---- main loop -----------------------------------------------------------
    def run(self, item) -> Result:
        usage, trace = Usage(), []
        ctx = dict(item.ctx)
        messages = [{"role": "user", "content": item.prompt}]

        if self.opts.use_planner:
            ask = ("\n\nBefore solving, write a plan of at most 5 short steps"
                   + (", naming the tools you will use" if self.tools else "") + ". Do not solve yet.")
            plan = self._chat(usage, trace, [{"role": "user", "content": item.prompt + ask}], "plan")
            messages = [{"role": "user", "content": item.prompt},
                        {"role": "assistant", "content": plan},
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

    def _execute(self, item, ctx, messages, usage, trace):
        for _ in range(self.opts.max_steps + 1):
            text = self._chat(usage, trace, messages, "act")
            messages = messages + [{"role": "assistant", "content": text or "(empty)"}]
            calls = TOOL_RE.findall(text or "")
            if ANSWER_RE.search(text or "") or not calls or not self.tools:
                return messages, extract_answer(text)
            name, arg = calls[0]
            out = call_tool(name, arg, ctx) if name in self.tools else f"Error: tool {name!r} is not available."
            trace.append({"step": "tool", "name": name, "arg": arg[:500], "result": out[:500]})
            messages = messages + [{"role": "user", "content": f"<result>\n{out}\n</result>"}]
        messages = messages + [{"role": "user", "content": "Tool budget used up. Give your final answer now."}]
        text = self._chat(usage, trace, messages, "act")
        return messages + [{"role": "assistant", "content": text or "(empty)"}], extract_answer(text)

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
                  "independently and compares. It must print exactly PASS, or FAIL: <reason>. Hard-code the "
                  "candidate answer as a string. Reply with only the code inside <tool name=\"python\"></tool>.")
        text = self._chat(usage, trace, [{"role": "user", "content": prompt}], "verify-write",
                          system="You write precise checking code.")
        m = TOOL_RE.search(text or "")
        if not m:
            return True, "No checker produced; accepting."
        out = run_python(m.group(2))
        if "FAIL" in out:
            return False, out[out.index("FAIL"):][:600]
        if "PASS" in out:
            return True, "Independent check passed."
        return True, "Checker inconclusive; accepting."

    def _agreement(self, item, answer, usage, trace):
        text = self._chat(usage, trace, [{"role": "user", "content": item.prompt + "\n\nThink step by step."}],
                          "verify-solve")
        other = extract_answer(text)
        a, b = normalize(self.card.domain, answer), normalize(self.card.domain, other)
        if not b or a == b:
            return True, "An independent solve agrees."
        return False, (f"An independent solve reached {other!r}, not {answer!r}. Re-examine the key step and "
                       "decide which is right.")
