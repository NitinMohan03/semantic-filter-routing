# semantic-filter-routing

Project 8, Direction 1. Does Jev's calibrated confidence let a cheap-model → strong-LLM
router for semantic filters skip more strong-LLM calls, with less per-query threshold tuning,
than a cheap LLM used as is or calibrated by us?

The router scores every record with a cheap model. Scores ≥ `hi` are accepted, scores ≤ `lo`
are rejected, and everything in between goes to the strong LLM. The study varies the **cheap
model and its calibration**, not the router.

**Final report:** [report/main.pdf](report/main.pdf) (ACM format, 8 pages).
**Slides:** [presentation/Group4_Calibrated_Routing.pptx](presentation/Group4_Calibrated_Routing.pptx)
(11 slides with speaker notes, about 6 minutes; [PDF](presentation/Group4_Calibrated_Routing.pdf)).

Headline results over 16 filters, at a target of 90% precision and 90% recall:
- With Jev in front, the router sends 49% of records to the strong LLM and meets the target on
  15 of 16 filters. The open cheap model, raw or calibrated, meets it only by sending everything.
- Thresholds set straight from the target, with no labels, work on all 12 SemBench filters but
  on only 1 of the 4 GoEmotions filters.
- Thresholds learned on the other filters transfer to 15 of 16 held-out filters.

| Question | Answered by (under `results/full16_labeloracle/report/`) |
|---|---|
| **Q1** How many strong-LLM calls does each cheap model avoid at a fixed precision/recall target? | `calls_at_target.csv`, `q1.csv`, `q1_paired.csv`, frontier plots |
| **Q2** Does a fixed, untuned threshold still meet the target? | `q2.csv` |
| **Q3** Do thresholds chosen on some filters transfer to unseen ones? | `lofo.csv`, `transfer.csv` |
| **Q4** When does it break (rare matches, vague or subjective filters)? | `failure_buckets.csv`, `failure_examples.csv` |

**Picking up from a teammate?** Read [docs/PLAN.md](docs/PLAN.md) (tasks, owners, decision
log; the newest decision wins) and the design and working rules below first.
[docs/decisions_and_learnings.md](docs/decisions_and_learnings.md) tells the story behind the
decisions: what we chose, why, and what went wrong along the way.

## Quick start (laptop, no models, about 1 minute)
Requires Python ≥ 3.11.
```
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,plots]"
python scripts/download_sembench.py         # pinned SemBench commit, checksum-verified
pytest                                      # offline: fakes stand in for every model
python scripts/reproduce.py configs/dryrun.yaml
```
The dry run uses synthetic scorers with known calibration and a mock oracle (human labels
with 2% flips). Its numbers test the pipeline; they are not findings.

## Real run (free GPU; about $1 for Jev and Claude Haiku)
The cheap model runs on a free Kaggle or Colab T4; Jev (D-13) and the Claude Haiku strong LLM
(D-20) are the only paid calls. Import [notebooks/kaggle_collect.ipynb](notebooks/kaggle_collect.ipynb)
into Kaggle, attach the `JEV_API_KEY`, `JEV_BASE_URL` and `ANTHROPIC_API_KEY` secrets and run
all cells; step by step in [docs/free_compute.md](docs/free_compute.md).

| Role | Model |
|---|---|
| Cheap model | `Qwen/Qwen2.5-1.5B-Instruct`, P(yes) from next-token logits |
| Strong LLM (oracle) | Main results: the human labels (a perfect oracle). Realistic oracle: Claude Haiku 5.5 (`claude-haiku-5-5`, paid, D-20) |
| Jev | `jev-1.14.0` on the TypeSafe API: `jev_prob` (yes/no probability), `jev_conf` (choice confidence); [docs/jev_api.md](docs/jev_api.md) |

1. **Pilot** (`configs/kaggle_pilot.yaml`, 3 filters × 100 records). `oracle_report.py` prints
   `GATE: PASS / FAIL / INCONCLUSIVE` for the oracle (balanced accuracy, decision D-11) and the
   projected hours for the full run, plus a `SCORER OK / WARN` check on Jev's scores (ties, AUC).
2. **Full collection** (`configs/kaggle_full.yaml`, 12 filters, about 16k pairs), then
   `reproduce.py --skip-collect` builds every table from the cache.
3. Download `outputs.zip` and unzip it into the repo. Everything after that runs offline.

No strong model we piloted (open 14B and 24B models, Claude Haiku 5.5 and Sonnet 5.5) beat Jev
against the human labels (decisions D-18, D-20). The main results therefore use the human labels
as the strong LLM, and Claude Haiku 5.5 gives the realistic comparison. The report states this
deviation from the proposal's "top-tier model".

## Pipeline
"Score once, route offline": every model sees every record once, responses are cached in
SQLite, and all experiments replay the cached scores.

```
python scripts/collect_scores.py   <cfg> [--offline]   # scores + oracle answers -> data/scores/<name>/<filter>.parquet
python scripts/oracle_report.py    <cfg>               # oracle vs cheap model; pilot gate
python scripts/calibrate.py        <cfg>               # temperature / Platt / isotonic on the calib split
python scripts/run_experiment.py   <cfg> [--oracle-mode human_labels]
python scripts/make_report_figs.py <cfg> [--oracle-mode human_labels]   # M4: Q1, Q2, label efficiency, frontier, ablation
python scripts/make_m5_report.py   <cfg> [--oracle-mode human_labels]   # M5: LOFO, category transfer, failure cases
python scripts/reproduce.py        <cfg> [--verify]    # all of the above from the cache, no model calls
```

- **Splits:** each filter is split 20 / 20 / 60 into calib / thresh / eval (seeded, stratified).
  Calibrators see calib only, thresholds are picked on thresh only, metrics use eval only.
- **Selectors:** `fixed_apriori` (hi = P\*, lo = 1 − R\*, no labels), `fixed_global`
  (leave-one-filter-out), `sample` (LOTUS-style), `adaptive` (simplified BARGAIN-style).
- **Baselines:** oracle on everything, cheap model only, random routing at the same budget.
- **Cost:** the primary metric is strong-LLM calls, counting routed records, threshold labels
  and calibration labels. `report/cost.csv` adds dollars and runtime per query: Jev at its
  measured token cost, the free local models at hosted reference prices (modeled).
- **Quality:** precision, recall and F1 against SemBench human labels; agreement with the
  oracle is reported separately (`*_vs_oracle`).
- **Reproducibility:** the SemBench commit and model revisions are pinned. `reproduce.py` runs
  with `SEMROUTE_OFFLINE=1`, so a cache miss stops the run instead of calling a model;
  `--verify` reruns from scratch and checks every table is identical.

Outputs: `results/<name>/report/` (tables as CSV plus `tables.md` / `tables_m5.md`, figures as
PNG), `results/<name>_labeloracle/report/` (the same tables with human labels as the oracle:
the main results, D-20), `results/<name>/calibration_*.csv` and
`reliability/*.png`.

## Data
12 SemBench text filters with human labels ([docs/tasks.md](docs/tasks.md)), plus 4 GoEmotions
filters (decision D-21):
- movie reviews (subjective): `positive`, `negative`, `enthusiastic`, `harsh`;
- medical symptoms (factual, rare at 4.2%): `allergy`, `acne`, `malaria`, `migraine`;
- medical grouped (each names its diseases, D-17): `skin`, `respiratory`, `fever_infection`, `digestive`;
- GoEmotions Reddit comments (subjective, 2,000 comments, labels from human raters; not part of
  SemBench): `emo_gratitude`, `emo_admiration`, `emo_anger` (rare), `emo_disappointment` (rare, vague).

`filters: []` in a config means the 12 SemBench filters; `configs/full16.yaml` lists all 16.
Caveats: without GoEmotions, every subjective filter comes from the movie reviews, so Q3's
category split is confounded with the dataset; the rare filters have about 30 positives in eval,
so their intervals are wide.

## Repository layout
| Path | Contents |
|---|---|
| `semroute/data/` | records, the single shared prompt, splits, SemBench loader |
| `semroute/scorers/` | cheap scorers (local LLM, Jev, synthetic) with caching and a cost ledger |
| `semroute/calibration/` | calibrators and calibration metrics (ECE, Brier, reliability) |
| `semroute/oracle/` | strong LLM: Claude Haiku (paid, D-20), local open model, mock (tests and dry runs) |
| `semroute/routing/` | router, threshold search, selectors, baselines |
| `semroute/experiments/` | score collection, routing grid, category transfer |
| `semroute/analysis/` | report tables, plots, failure examples, oracle pilot gate |
| `configs/` | `dryrun`; pilots (`kaggle_pilot`, `jev_local_pilot`, `claude_pilot_*`, `emotions_pilot`); full runs (`kaggle_full`, `kaggle_emotions`); `full16` for the 16-filter tables |
| `scripts/` | the pipeline commands above, plus `probe_jev.py` and `download_sembench.py` |
| `docs/` | plan, decisions and learnings, data survey, Jev API notes, free-GPU guide, report outline |
| `report/` | final report: `main.tex`, `refs.bib`, `make_figures.py` (rebuilds the figures from `results/`); build with `tectonic main.tex` |
| `presentation/` | slides with speaker notes, plus a PDF copy |

## Design rules
Do not break these without logging a decision in [docs/PLAN.md](docs/PLAN.md) §4.
1. **Same prompt for every model** (`render_prompt`): cheap model, strong LLM and Jev see identical text.
2. **Cache everything.** Anything that changes a model's output (quantization, revision, …) is part of the cache key.
3. **Split discipline.** Calibrators fit on calib only, thresholds on thresh only, metrics on eval only.
   `fixed_global` picks thresholds on the *other* filters' thresh splits.
4. **Route on log-odds, not probabilities.** Float64 probabilities saturate to exactly 0/1 when
   |logit| > ~37, which ties records. Score tables store `logit_<scorer>`.
5. **Common random numbers.** Every scorer gets the same labelled sample per (filter, n, seed),
   so scorer comparisons are paired.
6. **`fixed_apriori`** uses hi = P\*, lo = 1 − R\*: no labels, the purest calibration test (Q2).
7. **`adaptive` is a simplified BARGAIN** (Clopper–Pearson tests at δ/2 per side, batched, early
   stop). Its guarantee is approximate; the report says so.
8. **`sample` and `adaptive` depend only on the ranking of scores**, so monotone recalibration
   (temperature, Platt, isotonic) cannot change their results. Calibration only matters for the
   fixed thresholds.
9. **Costs.** `oracle_calls` = routed + threshold labels + calib labels (the primary metric).
   Dollars carry a basis column: `measured` (Jev's ledger tokens), `modeled` (reference price ×
   tokens for the free local models; the cheap-model price is an unverified placeholder) or
   `config`. Calibrated scorers are charged their calib labels; Jev is not.
10. **Oracle refusals and unparseable answers** are flagged in `oracle_refused` and stored as
    `False`, never guessed.

## Working rules
- One branch per piece of work, PR into `main`, reviewed by another teammate.
- Never commit `.env`, `data/` or `results/` (except `results/summary/`). Secrets go in `.env`,
  never in the tracked `.env.example`. Share big outputs as `outputs.zip`.
- Tests stay offline: fake every model. Run `pytest` before every commit.
- Plan changes go through PRs: log the decision in PLAN.md §4 first, then edit the tasks.
- Every new decision, result or lesson also goes into `docs/decisions_and_learnings.md`, in
  plain words.
- New knobs go in `semroute/config.py` with defaults that keep existing configs working; keep
  `configs/dryrun.yaml` runnable.
- Before running anything that calls a model, state its cost (calls and $). The paid
  components are Jev (D-13, D-15) and the Claude Haiku strong LLM (D-18, D-20); scope is
  otherwise frozen (D-16).
- Judge model quality by balanced accuracy, not accuracy or F1: "always no" is 95.8% accurate on
  the 4.2% filters.

## Status
Done. Both full runs are finished: SemBench (2026-12-06, $0.90) and GoEmotions (2026-12-08,
$0.42). The 16-filter tables (`configs/full16.yaml`) reproduce offline, and the final report and
slides are written (2026-12-09). Live status:
[docs/PLAN.md](docs/PLAN.md) §3.

## Team
- **Nitin Mohan:** data, splits, API setup, caching, experiment runner.
- **Tilak Bhansali:** score collection, calibration, calibration analysis and plots.
- **Nihal Ajayakumar:** routing pipeline and the threshold methods.
- **Everyone:** transfer study (Q3), failure cases (Q4) and the final report; each part has one
  owner and one reviewer.
