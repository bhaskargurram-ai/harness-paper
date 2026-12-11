# DomainHarness

A verifier-gated agent harness for LLMs, evaluated before and after on ten domains with public
datasets and their standard metrics. The plan and paper scope are in the project's plan doc.

The harness is one fixed loop: **plan, act with tools, check the answer with a domain verifier, retry
only when the check fails, then format.** Everything domain-specific lives in a short YAML card in
`dh/cards/`.

| Domain | Dataset | Metric | Verifier |
| --- | --- | --- | --- |
| math | MATH-500 | accuracy | model-written Python check |
| code | HumanEval+ and MBPP+ | pass@1 on hidden tests | visible examples run |
| sql | BIRD mini-dev | execution accuracy | query runs and returns rows |
| finance | FinQA | execution accuracy | model-written Python check |
| medicine | MedQA-USMLE 4 options | accuracy | independent second solve agrees |
| law | LegalBench (5 tasks) | accuracy, balanced per task | independent second solve agrees |
| hotpot | HotpotQA dev, BM25 over all dev paragraphs | EM and F1 | answer appears in retrieved evidence |
| ifeval | IFEval | prompt-level strict accuracy | model-written Python constraint check |
| planning | NATURAL PLAN calendar | exact match | model-written Python check |
| science | GPQA Diamond | accuracy | independent second solve agrees |

Verifiers never see gold answers or hidden tests. Code uses only the examples shown in the prompt;
IFEval and planning use a checker the model writes itself from the stated constraints.

## Conditions

`plain`, `cot`, `sc` (self-consistency, `--k`), `react` (same tools, no card, planner or verifier),
`self_refine`, `harness`, and `hybrid` (cheap model in the harness, escalating only failed checks
to `--strong`). Ablations: `--ablation no_card|no_planner|no_tools|no_verifier|no_retry|always_loop|budget0..3`.

## Setup

```bash
pip install -e ".[dev]"            # plus: pip install evalplus lm-eval math-verify
export ANTHROPIC_API_KEY=...       # or: ant auth login
export OPENAI_API_KEY=...
export HF_TOKEN=...                # GPQA Diamond is gated: accept its terms on Hugging Face first
export BIRD_DIR=/data/bird_minidev # BIRD mini-dev: mini_dev_sqlite.json + dev_databases/
```

Open model on RunPod: `vllm serve Qwen/Qwen3-8B --port 8000`, then use
`--model vllm:Qwen/Qwen3-8B@http://<pod>:8000/v1`.

## Run order (notebooks/)

| # | Notebook | Where | Cost (approx.) |
| --- | --- | --- | --- |
| 00 | `00_setup_and_checks` | Colab, CPU | $0: tests, BIRD download, every loader and scorer |
| 01 | `01_smoke_test_api` | Colab, CPU | about $50 (Opus is most of it): 50 items per domain, prints a projection of the full cost |
| 01b | `01b_recheck_harness` | Colab, CPU | about $8: re-runs only the harness after the tool-loop fix, Haiku and GPT |
| 02 | `02_open_model_runpod` | RunPod pod, 1 GPU | $15: vLLM, then all conditions for the open model |
| 03 | `03_main_runs_haiku` | Colab, CPU | all conditions on Haiku 5.5, 300 items per domain |
| 04 | `04_frontier_and_hybrid` | Colab, CPU | the main spend: Opus 5.5 and GPT-6.1 Sol on 150 items, hybrid on 300 |
| 05 | `05_ablations` | Colab, CPU | component removals and retry budgets on Haiku 5.5 |
| 06 | `06_summary_tables` | Colab, CPU | $0: merges all results into one table |

02 can run at the same time as 01 and 03. Stop after 01 and check the projected cost before 03 to 05.

## Run from the command line

```bash
python -m pytest -q tests                      # offline, uses a scripted mock model
N=50 bash scripts/smoke_test.sh                # about $15; measures real token use
python -m dh.run --domain math --model anthropic:claude-haiku-5-5 --condition harness --n 300
python -m dh.summarize --results results       # accuracy, 95% CI, tokens, $/item, McNemar vs harness
```

Results are appended to `results/<domain>/<model>__<condition>.jsonl` and runs resume where they
stopped. Claude refusals are scored as wrong answers rather than retried on another model, so every
number is attributable to the model it is labelled with.
