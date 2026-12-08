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

Every model response goes to `data/cache.sqlite`, so rerunning a step in the same session resumes and cached calls cost nothing. The cache lives in the session's working folder: when the session ends, it is gone unless the run was committed or `outputs.zip` was downloaded.

## Steps
Use [`notebooks/kaggle_collect.ipynb`](../notebooks/kaggle_collect.ipynb). It is made for *Run All*; every step stops the notebook if it fails.

1. On Kaggle: *File → Import Notebook*, upload the file.
2. *Session options*: Accelerator = GPU T4, Internet = on. *Add-ons → Secrets*: add and attach the three secrets above.
3. *Save Version → Save & Run All (Commit)*. It runs in the background for up to 12 h and keeps the output. (Plain *Run All* in the editor also works.)
4. When it finishes, download `outputs.zip` from the *Output* tab and unzip it into the local repo. All later work (seeds, targets, transfer, the report) runs offline from it.

What the notebook does:
- Checks the three secrets and the GPU, and stops with a clear message if one is missing.
- Clones the repo (branch set in the first cell; falls back to `main`), installs `.[local,plots,oracle,dev]`, downloads SemBench (pinned commit, checksums) and runs the offline tests.
- Skips the old 14B pilot unless `RUN_14B_PILOT = True` (it only reproduces the D-11 gate result and downloads about 30 GB).
- Runs the collection for `CONFIG` (first cell), then builds every table from the cache:
  - `configs/kaggle_emotions.yaml` (default): the 4 GoEmotions filters, 8k pairs, about 30 min, about $0.45 (D-21);
  - `configs/kaggle_full.yaml`: the 12 SemBench filters, about 16k pairs, about 1–2 h, about $0.90 (done 2026-12-06).
  ```
  python scripts/collect_scores.py <CONFIG>
  python scripts/oracle_report.py  <CONFIG>   # prints GATE: FAIL; expected (D-20)
  python scripts/reproduce.py      <CONFIG> --skip-collect   # calibrate, both oracle modes, M4 + M5 reports; no model calls
  ```
- Prints the spend per model from the ledger and writes `outputs.zip` (`data/cache.sqlite`, `data/ledger.sqlite`, `data/scores/`, `results/`).

**Merging a run into a local repo that already has a cache:** don't unzip over `data/`, which would replace the local cache and ledger. Unzip somewhere else, add the rows of its `cache.sqlite` (`INSERT OR IGNORE`) and `ledger.sqlite` to the local ones, and copy `data/scores/` and `results/` across. With both the `kaggle_full` and `kaggle_emotions` caches merged, `python scripts/reproduce.py configs/full16.yaml` builds the 16-filter tables offline.

About the gate in `oracle_report.py` (D-11): it uses **balanced accuracy**, not accuracy or F1, because on a 4.2% filter "always no" is 95.8% accurate and on `movie_positive` (74% positive) "always yes" has F1 0.85. PASS needs, in each scenario, oracle balanced accuracy ≥ 0.85, a lead of ≥ 0.05 over the cheap model, and `both_wrong` ≤ 0.05, counting only filters with ≥ 10 positives and negatives. The 14B, Mistral-24B, Claude Haiku 5.5 and Sonnet 5.5 all failed it; D-20 settles the strong model.

## Reporting caveats
- **Oracle cost:**
  - Haiku's `oracle_usd` is *measured*: real ledger tokens × its list price (`oracle_cost_basis` = `measured`).
  - Lead with `oracle_calls` and `saved_frac`, which are the Q1 metric and also apply to the label-oracle results.
- **Oracle latency** is measured on the free GPU, so it depends on the hardware. Report it as relative to the cheap model, not as absolute seconds.
- **The oracle is imperfect.** Results are scored against human labels. The `*_vs_oracle` columns and the `_labeloracle` ablation separate routing error from the oracle's own error.
- **Model revisions are pinned** (D-12) to Hugging Face commit SHAs in `configs/kaggle_*.yaml`, so the pilot, the full run and any rerun load identical weights. The revision is part of the cache key: changing it re-scores everything. `tests/test_configs.py` fails if a real-model config goes back to `main`.
