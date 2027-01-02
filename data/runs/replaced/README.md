Rows that the paper no longer uses, kept for the record.

- `qwen30b_instruct_2507/`, `qwen30b_mixed_more/`: the first run of Qwen3-30B-A3B used the non-reasoning version
  Qwen3-30B-A3B-Instruct-2507, and its further repeats came from the reasoning version. The run was repeated in full with the
  reasoning version (`data/part3/qwen30b_run4`, `_more`), which is now `data/runs/qwen30b` and `data/runs/qwen30b_more`.
- `gemma12b*_sql.jsonl`: database queries that Gemma-3-12B wrote in code fences were read as empty. The tasks were answered again
  with a corrected reader (`data/part3/gemma12b_sql1..3`).
- `data/part3/qwen30b_sql2`, `_sql3`: a repetition of the database tasks of runs 2 and 3 with the corrected reader. Those two runs had
  no unreadable answers, so the paper keeps their original rows.
