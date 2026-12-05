# Running the models for free (Kaggle / Colab)

What runs where:
- **Cheap model:** `Qwen/Qwen2.5-1.5B-Instruct` on the free GPU (minutes). It reads yes/no next-token logits; prefill only, no generation.
- **Jev** (paid, TypeSafe API, D-13): about $0.30 for the full run.
- **Strong LLM:** Claude Haiku 5.5 (paid, D-20): about $0.65 for the full run. The main results use the human labels as the oracle, which needs no calls.

The old 14B strong model (`configs/kaggle_pilot.yaml`, 4-bit, about 9–10 GB of VRAM) is kept only to reproduce the D-11 gate result.

## Where to run

| | Kaggle (recommended) | Colab free |
|---|---|---|
| GPU | T4 ×2 or P100, about 30 GPU-h per week | T4, availability varies |
| Session | up to 12 h | disconnects when idle or after a few hours |
| Setup | phone-verified account; turn on Internet in notebook settings | Google account |
| Secrets | Add-ons → Secrets: `JEV_API_KEY`, `JEV_BASE_URL` (`https://api.typesafe.ai`), `ANTHROPIC_API_KEY` | 🔑 Secrets: the same three |

Disconnects are harmless. Every model response goes to `data/cache.sqlite`, so rerunning the same command resumes and cached calls cost nothing.

Only the optional 14B pilot downloads large weights (about 30 GB in fp16); skip it for the full run.

## Steps
Use [`notebooks/kaggle_collect.ipynb`](../notebooks/kaggle_collect.ipynb). It also works on Colab: its first cell picks the right secrets API. The notebook does the following:

1. Clones the repo into the working directory and runs `pip install -e .[local,plots]`.
2. Runs `python scripts/download_sembench.py`, which fetches the pinned commit and verifies checksums.
3. Runs the **pilot**, `configs/kaggle_pilot.yaml` (3 filters × 100 records: `movie_positive`, `med_skin`, `med_allergy`):
   ```
   python scripts/collect_scores.py configs/kaggle_pilot.yaml
   python scripts/oracle_report.py  configs/kaggle_pilot.yaml --project configs/kaggle_full.yaml
   python scripts/calibrate.py      configs/kaggle_pilot.yaml
   python scripts/run_experiment.py configs/kaggle_pilot.yaml
   ```
4. Checks the **gate** from the `oracle_report.py` output:
   - The script prints `GATE: PASS / FAIL / INCONCLUSIVE` (rule and defaults: decision D-11 in `docs/PLAN.md`).
   - It uses **balanced accuracy**, not accuracy or F1: on a 4.2% filter "always no" is 95.8% accurate, and on `movie_positive` (74% positive) "always yes" has F1 0.85. Balanced accuracy is 0.5 for any constant answer.
   - PASS: in each scenario (movie, medical), the oracle's mean balanced accuracy is ≥ 0.85 and beats the cheap model by ≥ 0.05; mean `both_wrong` ≤ 0.05. Only filters with ≥ 10 positives and ≥ 10 negatives count.
   - `--project configs/kaggle_full.yaml` prints a lower-bound estimate of the full run's hours.

   The 14B (and Mistral-24B, Claude Haiku 5.5 and Sonnet 5.5) all failed this gate; D-20 settles the strong model, so this step is only for the record.
5. Runs the **full collection**, `configs/kaggle_full.yaml` (12 filters, about 16k pairs). Expect well under an hour: the cheap model is fast on a T4, and Jev and Haiku are API calls. Then:
   ```
   python scripts/collect_scores.py configs/kaggle_full.yaml
   python scripts/oracle_report.py  configs/kaggle_full.yaml
   python scripts/reproduce.py      configs/kaggle_full.yaml --skip-collect   # calibrate, both oracle modes, M4 + M5 reports; no model calls
   ```
6. Downloads `outputs.zip`, which holds `data/cache.sqlite`, `data/ledger.sqlite`, `data/scores/` and `results/`. Unzip it into the local repo. All later experiments (seeds, targets, transfer) then run offline on a laptop from the cached scores.

## Reporting caveats
- **Oracle cost:**
  - Haiku's `oracle_usd` is *measured*: real ledger tokens × its list price (`oracle_cost_basis` = `measured`).
  - Lead with `oracle_calls` and `saved_frac`, which are the Q1 metric and also apply to the label-oracle results.
- **Oracle latency** is measured on the free GPU, so it depends on the hardware. Report it as relative to the cheap model, not as absolute seconds.
- **The oracle is imperfect.** Results are scored against human labels. The `*_vs_oracle` columns and the `_labeloracle` ablation separate routing error from the oracle's own error.
- **Model revisions are pinned** (D-12) to Hugging Face commit SHAs in `configs/kaggle_*.yaml`, so the pilot, the full run and any rerun load identical weights. The revision is part of the cache key: changing it re-scores everything. `tests/test_configs.py` fails if a real-model config goes back to `main`.
