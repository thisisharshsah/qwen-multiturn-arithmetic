# Multi-Turn Arithmetic with LoRA (`Qwen2.5-0.5B-Instruct`)

Evaluation and analysis artifacts for **Deep Learning Project 3**, comparing three setups on an arithmetic task split across `1`, `3`, `6`, and `12` user turns:

- **`base`**: frozen `Qwen/Qwen2.5-0.5B-Instruct`
- **`p2_adapter`**: Project 2 single-turn arithmetic LoRA adapter (SFT warm start + hard-focus GRPO, `946,176` trainable params)
- **`mt_lora`**: multi-turn LoRA adapter trained to wait on partial turns before solving on the final turn

## Evaluation Split and Protocol (`code/multiturn_eval.py`)

- **Split**: `validation.csv` rows `100` to `149` (`n = 50` expressions per seed)
- **Seeds**: `0`, `1`, `2` (3 seeds total)
- **Turn counts**: `1`, `3`, `6`, `12`
- **Chat protocol**: full task prompt split into `k` pieces with `split_task`; for `k > 1`, `FINAL_REQUEST` is appended to the final piece; full chat history is kept across turns; adapters are loaded with `merge_and_unload()`
- **CLI defaults**: `--batch 32`, `--max-new-tokens 128`, `--temperature 0.7` (`0` means greedy decoding)
- **Output format**: only the final reply is scored with the strict `FINAL:` parser from `reward.py` (`FINAL: <integer>` as the last nonempty line, max 6 digits)

## Summary Results (`results/results_summary.csv`)

| Method | Turns | Mean Acc | Std Acc | Min–Max Acc | Mean Invalid |
|---|---:|---:|---:|---:|---:|
| `base` | 1 | 38.67% | 2.31% | 36.00%–40.00% | 0.67% |
| `base` | 3 | 64.67% | 3.06% | 62.00%–68.00% | 0.67% |
| `base` | 6 | 74.00% | 4.00% | 70.00%–78.00% | 1.33% |
| `base` | 12 | 4.00% | 4.00% | 0.00%–8.00% | 2.67% |
| `p2_adapter` | 1 | 96.67% | 2.31% | 94.00%–98.00% | 0.00% |
| `p2_adapter` | 3 | 89.33% | 4.16% | 86.00%–94.00% | 0.67% |
| `p2_adapter` | 6 | 80.00% | 2.00% | 78.00%–82.00% | 0.00% |
| `p2_adapter` | 12 | 4.00% | 0.00% | 4.00%–4.00% | 24.67% |
| `mt_lora` | 1 | 99.33% | 1.15% | 98.00%–100.00% | 0.00% |
| `mt_lora` | 3 | 94.67% | 1.15% | 94.00%–96.00% | 0.00% |
| `mt_lora` | 6 | 89.33% | 1.15% | 88.00%–90.00% | 0.00% |
| `mt_lora` | 12 | 24.67% | 3.06% | 22.00%–28.00% | 8.00% |

### 12-Turn Per-Seed Breakdown

| Method | Seed | Accuracy | Invalid | Runtime (s) |
|---|---:|---:|---:|---:|
| `base` | 0 | 0.0% (0/50) | 0.0% (0/50) | 1236.6 |
| `base` | 1 | 4.0% (2/50) | 6.0% (3/50) | 1306.5 |
| `base` | 2 | 8.0% (4/50) | 2.0% (1/50) | 1361.9 |
| `p2_adapter` | 0 | 4.0% (2/50) | 30.0% (15/50) | 729.7 |
| `p2_adapter` | 1 | 4.0% (2/50) | 26.0% (13/50) | 752.9 |
| `p2_adapter` | 2 | 4.0% (2/50) | 18.0% (9/50) | 955.9 |
| `mt_lora` | 0 | 22.0% (11/50) | 4.0% (2/50) | 185.3 |
| `mt_lora` | 1 | 28.0% (14/50) | 10.0% (5/50) | 178.8 |
| `mt_lora` | 2 | 24.0% (12/50) | 10.0% (5/50) | 201.5 |

`mt_lora` is also ~4–7x faster at 12 turns (`178.8–201.5 s` vs `729.7–955.9 s` for `p2_adapter` and `1236.6–1361.9 s` for `base`) because it replies concisely (`"Noted. Please send the rest of the task."`) on intermediate turns instead of attempting premature calculations or verbose refusals.

## 12-Turn Failure Modes (from `*_samples.jsonl`, 3 seeds x 50 rows)

- **`mt_lora` (37/150 = 24.67% correct, 12/150 = 8.00% invalid)**: Waits cleanly on turn 1 across all inspected rows (`"Noted. Please send the rest of the task."`), so failures come from cross-turn reconstruction rather than turn-1 chatter:
  - **Truncated trailing subtraction on `a * b - c`**: Across all 3 seeds (`33` total rows), `7/33` are correct and **`16/33` compute `a * b` accurately but stop before `- c`** (seed 0: 6/11; seed 1: 5/11; seed 2: 5/11). On `validation_0141` (`67 * 78 - 39`), `mt_lora` computes `67 * 78 = 5226` accurately on all 3 seeds and drops `- 39`.
  - **Lost/corrupted operands**: Multi-step `(a - b) * c` rows frequently drop the leading subtraction or sign, and single-operator rows occasionally swap digits or repeat operands.
  - **Strict `FINAL:` format errors**: `11/12` invalid rows stop after decomposing the first operand and dump space-separated pieces after `FINAL:` (e.g., `FINAL: 60 8`, `FINAL: 30 3 3`); `1/12` (`seed 0`, `validation_0149`) computes the right answer inline (`... = 134 FINAL: 134`) without a newline.
- **`p2_adapter` (6/150 = 4.00% correct, 37/150 = 24.67% invalid)**: Solves incomplete turn-1 fragments prematurely (e.g., `39 + 0 = 39`, `86 - 86 = 0`, or runaway multiplication chains), polluting the context. Across all 3 seeds, **`38/150` (25.3%) collapse to `42`** (seed 0: 15, seed 1: 12, seed 2: 11). Invalid replies are mostly bare integers (`42`, `107`, `266`) or inline `FINAL:` lines (`204 FINAL: 204`).
- **`base` (6/150 = 4.00% correct, 4/150 = 2.67% invalid)**: Refuses/asks for clarification on turn 1 or solves a fragment, then frequently falls back to `FINAL: 42`: **`40/150` (26.7%)** across seeds (seed 0: 18, seed 1: 12, seed 2: 10).

## Repository Contents

**`code/`** (the scripts import each other by module name, so they stay together in this folder)

- `code/analyze.py` — aggregates per-method CSVs and generates summary tables and plots (labels charts with `validation.csv rows 100 to 149`); writes CSVs to `results/` and plots to `figures/`
- `code/baseline.py` — multi-turn baseline: `split_task`, `FINAL_REQUEST`, seeding and batched generation shared by evaluation and training
- `code/infer.py` — Project 2 greedy single-turn inference with a LoRA adapter (writes `submission.csv` and a `.jsonl` trace); imported by `baseline.py`
- `code/reward.py` — strict `FINAL:` answer parser, GRPO reward and the standard task prompt
- `code/train_pipeline.py` — Project 2 SFT warm start, GRPO training and greedy evaluation; provides `make_trace` for verified step-by-step targets
- `code/multiturn_eval.py` — multi-turn evaluation of `base`, `p2_adapter` and `mt_lora` over 1, 3, 6 and 12 turns, writing per-seed CSVs and `*_samples.jsonl`
- `code/train_multiturn.py` — trains the `mt_lora` adapter on split chats, starting from the Project 2 adapter

**`results/`**

- `results/results_test_base.csv`, `results/results_test_mt_lora.csv`, `results/results_test_p2_adapter.csv` — per-seed evaluation outputs
- `results/results_summary.csv` — aggregated mean/std/min/max accuracy and invalid rates
- `results/results_by_difficulty.csv` — accuracy by task difficulty and turn count, pooled over seeds

**`figures/`**

- `figures/plot_accuracy_vs_turns.png`, `figures/plot_invalid_vs_turns.png`, `figures/plot_per_seed.png`, `figures/plot_difficulty.png` — generated figures

**`report/`**

- `report/qwen-multiturn-arithmetic.tex`, `report/qwen-multiturn-arithmetic.pdf` — the Project 3 report source and PDF (build from inside `report/`; figures load from `../figures/`)

## Reproducing Plots (Including Difficulty Breakdown)

Copy the three `results_test_*_samples.jsonl` files into `results/`, next to the CSVs, then run `code/analyze.py` from the top of the repository with a Python environment that has `matplotlib` installed (e.g., `~/Downloads/.venv`):

```bash
cp ~/Downloads/results_test_*_samples.jsonl results/
~/Downloads/.venv/bin/python code/analyze.py --force \
  results/results_test_base.csv \
  results/results_test_mt_lora.csv \
  results/results_test_p2_adapter.csv
```

Summary CSVs are written to `results/` and plots to `figures/`. With the `*_samples.jsonl` files present, `analyze.py` also generates `results/results_by_difficulty.csv` and `figures/plot_difficulty.png`.

## Notes for Reporting

- Document that all reported metrics use `validation.csv` rows `100` to `149` (`n = 50`/seed), along with training set size and any `FINAL: <number>` prompt changes relative to earlier baselines.
