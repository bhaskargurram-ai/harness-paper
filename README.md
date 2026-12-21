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
to `--strong`). Ablations: `--ablation no_card|plan_act|no_tools|no_verifier|no_retry|always_loop|budget0..3`.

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

## Review round 2 (IST revision)

The CPU analyses need no new model calls and run in about 40 seconds:

```
python scripts/paper_stats_review2.py      # -> paper/stats_review2.json, paper/ist/figs/{pareto,breakeven}.pdf
python scripts/make_ist_tables_review2.py  # -> paper/ist/tables/r2_*.tex
```

They cover the repeats x transformations grid and Pareto front (R4), the error-dependence decision rule on
held-out halves (R2), selection-aware threshold choice (R3), two-level bootstrap and Holm/BH over all gate
comparisons (R5), the non-saturated domain pool (R6a), cost scenarios and break-even GPU price (R7a), token
leakage (R7c), and per-domain learn-then-test and conformal selection (R10).

The new model runs are split into notebooks that can run at the same time, each on its own Colab runtime.
Every notebook writes to `MyDrive/domainharness/review_runs/` and zips its outputs at the end.

| # | Notebook | Runtime | What it adds |
| --- | --- | --- | --- |
| 10 | `10_gpu_qwen8b_code_nothink_verifier` | A100 40GB | Qwen3-8B on code (HumanEval+, MBPP+), thinking off, Qwen judging Phi-4 |
| 11 | `11_gpu_qwen8b_third_run` | A100 40GB | third Qwen3-8B run, temperature 1.0 with four repeats |
| 12 | `12_gpu_phi4_code_verifier_temps` | A100 40GB | Phi-4 on code, Phi-4 judging Qwen, four repeats at T=0.3 and 0.6 |
| 13 | `13_gpu_llama_runs` | L4 | Llama-3.2-3B and Llama-3.1-8B runs 2 and 3, four repeats |
| 14 | `14_gpu_gemma12b_runs` | A100 40GB | Gemma-3-12B runs 2 and 3, four repeats |
| 15 | `15_gpu_qwen30b_runs` | A100 80GB | Qwen3-30B-A3B runs 2 and 3, four repeats |
| 16 | `16_gpu_dev_split` | A100 40GB | Qwen3-8B and Phi-4 on the 700 development tasks (threshold chosen on dev only) |
| 20 | `20_api_hosted_fresh_and_code` | CPU | three hosted models on the fresh tasks and on code |
| 21 | `21_api_hosted_verifier` | CPU | Claude Haiku 5.5 as a verifier of both small models |
| 22 | `22_cpu_leakage_entities` | CPU | sensitive-entity counts (Presidio) for the leakage table |

To run them on RunPod instead of Colab (one pod per GPU notebook, one small pod for 20-22):

```
python scripts/runpod_launch.py launch   # needs RUNPOD_API_KEY; passes HF_TOKEN, ANTHROPIC_API_KEY, OPENAI_API_KEY
python scripts/runpod_launch.py status   # progress, read from each pod on port 8000
python scripts/runpod_launch.py fetch    # results into data/review_runs/<pod>/
python scripts/runpod_launch.py terminate
```

Each pod runs `scripts/runpod_runner.py`, which turns the notebooks' job cells into a plain script and stops the pod
three hours after it finishes.

Secrets: `HF_TOKEN` (10-15), `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` (20, 21). Copy the zips back into `data/`
and rerun the two scripts above; the red `[...]` placeholders in `paper/ist/main.tex` mark where the results go.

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
