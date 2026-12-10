# semantic-filter-routing

**Group 4, Project 8 (Direction 1):** Nitin Mohan, Tilak Bhansali, Nihal Ajayakumar.

Suppose you want to find every review that praises a movie. Asking a large model to read
every review gets expensive. We tested whether a smaller model could handle the clear cases
and leave the ambiguous ones for the larger model.

So basically, when a semantic filter asks an LLM a yes/no question about each row in a table,
a router can decide which rows actually need the larger model. A cheap model scores every
row. Rows scoring at least `hi` are accepted, rows scoring at most `lo` are rejected, and
everything in between goes to the stronger LLM. Picking `lo` and `hi` usually needs labelled
samples for every new query.

We asked whether **Jev's calibrated confidence scores** make this cheaper: fewer strong-LLM
calls at a fixed precision/recall target, and less per-query threshold tuning, compared with a
small open LLM used as is or calibrated by us. We kept the routing methods fixed and only
changed the cheap model and its calibration.

- **Final report:** [report/main.pdf](report/main.pdf) (ACM format, 8 pages)
- **How the project evolved:** [docs/decisions_and_learnings.md](docs/decisions_and_learnings.md)
  explains what we decided, why, and what went wrong along the way.
  [docs/PLAN.md](docs/PLAN.md) holds our task list and formal decision log (D-0, D-1, …).

## Results
Over 16 filters, at a target of 90% precision and 90% recall:
- With Jev as the cheap model, the router sends **49%** of rows to the strong LLM and meets the
  target on 15 of 16 filters. The open model, raw or calibrated, meets it only by sending
  every row.
- Thresholds taken straight from the target, with no labels at all, work on all 12 SemBench
  filters but on only 1 of the 4 GoEmotions filters.
- Thresholds learned on the other filters transfer to 15 of 16 held-out filters.
- Neither cheap model meets the target on its own, and routing the same share of rows at random
  meets it in only 1–2% of runs, so the ranking of the scores is what makes routing work.

| Research question | Output files (under `results/full16_labeloracle/report/`) |
|---|---|
| **Q1** How many strong-LLM calls does each cheap model avoid at a fixed precision/recall target? | `calls_at_target.csv`, `q1.csv`, `q1_paired.csv`, frontier plots |
| **Q2** Does a fixed, untuned threshold still meet the target? | `q2.csv` |
| **Q3** Do thresholds chosen on some filters transfer to unseen ones? | `lofo.csv`, `transfer.csv` |
| **Q4** When does it break (rare matches, vague or subjective filters)? | `failure_buckets.csv`, `failure_examples.csv` |

## Quick start (laptop, no models, about 1 minute)
Requires Python 3.11 or newer.
```
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,plots]"
python scripts/download_sembench.py         # pinned SemBench commit, checksum-verified
pytest                                      # offline tests; every model is replaced by a fake
python scripts/reproduce.py configs/dryrun.yaml
```
The dry run uses synthetic scorers with known calibration and a mock oracle (human labels with
2% flips). It checks the pipeline end to end; its numbers are not findings.

## Full run (free GPU; about $1.32 in API costs)
The open model runs on a free Kaggle or Colab T4. Jev (D-13) and the Claude Haiku strong LLM
(D-20) are the only paid parts. Import [notebooks/kaggle_collect.ipynb](notebooks/kaggle_collect.ipynb)
into Kaggle, add the `JEV_API_KEY`, `JEV_BASE_URL` and `ANTHROPIC_API_KEY` secrets and run all
cells. Step-by-step instructions are in [docs/free_compute.md](docs/free_compute.md).

| Role | Model |
|---|---|
| Open cheap model | `Qwen/Qwen2.5-1.5B-Instruct`, P(yes) from next-token logits |
| Jev | `jev-1.14.0` on the TypeSafe API: `jev_prob` (yes/no probability) and `jev_conf` (choice confidence); see [docs/jev_api.md](docs/jev_api.md) |
| Strong LLM (oracle) | Main results: the human labels (a perfect oracle). Realistic oracle: Claude Haiku 5.5 (D-20) |

1. **Pilot** (`configs/kaggle_pilot.yaml`, 3 filters × 100 records). `oracle_report.py` checks the
   oracle against the labels with balanced accuracy (PASS / FAIL / INCONCLUSIVE, D-11), projects
   the full-run time, and checks Jev's scores for ties and AUC.
2. **Full collection** (`configs/kaggle_full.yaml` for SemBench, `configs/kaggle_emotions.yaml`
   for GoEmotions), then `reproduce.py --skip-collect` builds every table from the cache.
3. Download `outputs.zip` and unzip it into the repo. Everything after that runs offline;
   `configs/full16.yaml` builds the combined 16-filter tables.

The proposal planned a top-tier model as the strong LLM. None of the models we piloted (open
14B and 24B models, Claude Haiku 5.5 and Sonnet 5.5) was more accurate than Jev against the
human labels (D-18, D-20). The main results therefore use the human labels as the oracle, and
Claude Haiku 5.5 gives the realistic comparison. The report discusses this change.

## Pipeline
We score once and route offline: every model sees every record once, the responses are cached
in SQLite, and all experiments replay the cached scores.

```
python scripts/collect_scores.py   <cfg> [--offline]   # scores + oracle answers -> data/scores/<name>/<filter>.parquet
python scripts/oracle_report.py    <cfg>               # oracle vs cheap model; pilot check
python scripts/calibrate.py        <cfg>               # temperature / Platt / isotonic on the calib split
python scripts/run_experiment.py   <cfg> [--oracle-mode human_labels]
python scripts/make_report_figs.py <cfg> [--oracle-mode human_labels]   # Q1, Q2, label efficiency, frontier, ablation
python scripts/make_m5_report.py   <cfg> [--oracle-mode human_labels]   # leave-one-filter-out, category transfer, failure cases
python scripts/reproduce.py        <cfg> [--verify]    # all of the above from the cache, no model calls
```

- **Splits:** each filter is split 20 / 20 / 60 into calib / thresh / eval (seeded, stratified).
- **Threshold selectors:** `fixed_apriori` (hi = P\*, lo = 1 − R\*, no labels), `fixed_global`
  (learned on the other filters), `sample` (LOTUS-style) and `adaptive` (simplified
  BARGAIN-style).
- **Baselines:** the oracle on every row, the cheap model alone, and random routing with the
  same budget.
- **Grid:** 4 precision/recall targets, label budgets of 50 to 500, 10 seeds.
- **Cost:** the main measure is the number of strong-LLM calls, counting routed rows, threshold
  labels and calibration labels. `report/cost.csv` adds dollars and runtime per query.
- **Quality:** precision, recall and F1 against the human labels; agreement with the oracle is
  reported separately (`*_vs_oracle`).
- **Reproducibility:** the data and model versions are pinned. `reproduce.py` runs with
  `SEMROUTE_OFFLINE=1`, so a cache miss stops the run instead of calling a model, and
  `--verify` reruns from scratch and checks that every table is identical.

Outputs go to `results/<name>/report/` (tables as CSV and Markdown, figures as PNG) and
`results/<name>_labeloracle/report/` (the same tables with the human labels as the oracle,
which are the main results), plus `results/<name>/calibration_*.csv` and `reliability/*.png`.

## Data
12 SemBench text filters with human labels ([docs/tasks.md](docs/tasks.md)) and 4 GoEmotions
filters (D-21):
- movie reviews (subjective): `positive`, `negative`, `enthusiastic`, `harsh`;
- medical symptoms (factual, rare at 4.2%): `allergy`, `acne`, `malaria`, `migraine`;
- medical groups (each names its diseases, D-17): `skin`, `respiratory`, `fever_infection`, `digestive`;
- GoEmotions Reddit comments (subjective, 2,000 comments, labels from human raters):
  `emo_gratitude`, `emo_admiration`, `emo_anger` (rare), `emo_disappointment` (rare, vague).

`filters: []` in a config means the 12 SemBench filters; `configs/full16.yaml` lists all 16. The
rare filters have only 30–43 positives in eval, so their confidence intervals are wide.

## Design choices
- **One shared prompt.** The open model, Jev and the strong LLM all see identical text
  (`render_prompt`), so differences come from the models and not the wording.
- **Everything is cached.** The cache key includes every setting that can change a model's
  answer (model, revision, quantization, prompt), so reruns never reuse a stale answer.
- **Strict splits.** Calibrators are fitted on calib only, thresholds are picked on thresh only,
  and metrics use eval only. `fixed_global` learns its thresholds on the other filters'
  thresh splits.
- **Routing on log-odds.** Float64 probabilities saturate to exactly 0 or 1 when |logit| > ~37,
  which ties rows and breaks the threshold search, so the score tables store `logit_<scorer>`.
- **Paired comparisons.** Every scorer gets the same labelled sample for a given filter, label
  budget and seed, so scorer comparisons are paired.
- **Calibration only matters for fixed thresholds.** `sample` and `adaptive` depend only on the
  ranking of the scores, which monotone recalibration (temperature, Platt, isotonic) does not
  change.
- **`adaptive` is a simplified BARGAIN.** It uses Clopper–Pearson tests at δ/2 per side with
  batched sampling and an early stop, so its guarantee is approximate.
- **Costs.** `oracle_calls` = routed rows + threshold labels + calibration labels. Jev's dollars
  are measured from its token usage; the open model's are estimated from a placeholder hosted
  price. Calibrated scorers are charged their calibration labels; Jev is not.
- **Refusals.** Oracle refusals and unparseable answers are flagged in `oracle_refused` and
  counted as "no", never guessed.

## Repository layout
| Path | Contents |
|---|---|
| `semroute/data/` | records, the shared prompt, splits, data loading (SemBench and GoEmotions, in `sembench.py`) |
| `semroute/scorers/` | cheap scorers (local LLM, Jev, synthetic) with caching and a cost ledger |
| `semroute/calibration/` | calibrators and calibration metrics (ECE, Brier, reliability) |
| `semroute/oracle/` | strong LLM: Claude Haiku (D-20), local open model, mock (tests and dry runs) |
| `semroute/routing/` | router, threshold search, selectors, baselines |
| `semroute/experiments/` | score collection, routing grid, category transfer |
| `semroute/analysis/` | report tables, plots, failure examples, oracle pilot check |
| `configs/` | `dryrun`; pilots (`kaggle_pilot`, `jev_local_pilot`, `claude_pilot_*`, `emotions_pilot`); full runs (`kaggle_full`, `kaggle_emotions`); `full16` for the 16-filter tables |
| `scripts/` | the pipeline commands above, plus `probe_jev.py` and `download_sembench.py` |
| `notebooks/` | Kaggle notebook for the GPU runs |
| `docs/` | plan and decision log, decisions and learnings, data survey, Jev API notes, free-GPU guide, report outline |
| `report/` | final report: `main.tex`, `refs.bib`, `make_figures.py` (rebuilds the figures from `results/`); build with `tectonic main.tex` |
| `presentation/` | slides with speaker notes, plus a PDF copy |

`data/` and `results/` are not committed; the full outputs are shared as `outputs.zip`. API keys
go in a local `.env` file (see `.env.example`).

## Team
- **Nitin Mohan:** data loading and splits, Jev integration, response cache and ledger,
  experiment runner and cost model, Kaggle runs, reproducibility.
- **Tilak Bhansali:** cheap-model scorer, calibration methods and metrics, Q2 and Q4 analysis.
- **Nihal Ajayakumar:** router, threshold search and selectors, baselines, Q1, label efficiency
  and Q3 analysis.
