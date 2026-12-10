# Development plan

This is the team's single source of truth for **what to build, in what order, and why**. It covers the remaining tasks, how each is done, and every decision made along the way.

`README.md` (repo root) explains how to work in the repo: setup, pipeline, design and working rules. This file says what to work on.

## How to use and edit this plan
For people and coding agents alike:

1. **Before starting work:**
   - Run `git pull`, then read §4 (Decision log), newest entries first.
   - Run `git log -p -- docs/PLAN.md` to see what changed since you last looked.
   - **The newest decision wins** over any older text in this file, in `README.md`, or in the code.
2. **Claim a task** before working on it: set its `Owner` and change `Status` to `in progress`, in a small commit or PR. This stops two people (or two agents) from doing the same work.
3. **Changing the plan:**
   - If scope, method, metric or ordering changes, add a decision to §4 *first* (next `D-` number, date, who, what, why, and what it supersedes).
   - Then update the affected tasks in §3. Never silently rewrite a task's meaning.
   - Explain the decision in plain words in `docs/decisions_and_learnings.md` (why we chose it, what it replaced).
4. **Finishing a task:** set `Status` to `done` and add one line of evidence, such as the PR number, the output file, or the key numbers. Add new results and anything that went wrong to `docs/decisions_and_learnings.md`.
5. **Conflicts:** if the plan, a decision and the code disagree, or two teammates' decisions conflict, an agent must **stop and ask a human**. It must not pick a side on its own.
6. Plan edits go through PRs like code. Keep the diff small, so the decision is reviewable.

Status values: `todo` · `in progress` · `blocked (<why>)` · `done` · `dropped (see D-x)`.

---

## 1. Goal and scope
Test whether **Jev's calibrated scores** make cheap-model → strong-LLM routing for semantic filters:
- (a) skip more strong-LLM calls at a fixed precision/recall target, and
- (b) need less per-query threshold tuning.

The comparison is against an uncalibrated cheap LLM and the same cheap LLM calibrated by us (temperature, Platt, isotonic). This answers **Q1–Q4** from the proposal (`README.md`).

**In scope:**
- **Scorers:** `jev_prob`, `jev_conf`, `cheap_raw` and `cheap_raw_{temp,platt,iso}`.
- **Selectors:** `fixed_apriori`, `fixed_global`, `sample` (LOTUS-style) and `adaptive` (BARGAIN-style).
- **Baselines:** oracle-all, cheap-only and random routing at a matched budget.
- **Data:** the 12 SemBench text filters.
- **Grid:**
  - targets {(0.8, 0.8), (0.9, 0.9), (0.95, 0.9), (0.9, 0.95)};
  - 10 seeds;
  - threshold-label budgets n ∈ {50, 100, 200, 500}.

**Out of scope (frozen, D-16):**
- A new routing algorithm or threshold method.
- New infrastructure (Spark, a database, a service): the data fits one machine.
- Paid APIs (D-4), except Jev itself (D-13, about $0.30 in total). No paid oracle.
- Stretch only, after M5 is done: an extra dataset (T5.5) and a second cheap open model (T5.6).

## 2. Milestones
| # | Milestone | Owner (proposal) | Done when |
|---|---|---|---|
| M1 | Setup and data | Nitin | Pilot runs end-to-end; cost per 1k records is known for each model |
| M2 | Scores and calibration | Tilak | Score tables in `data/scores/`, plus a calibration summary (ECE, Brier per model per filter) |
| M3 | Routing pipeline | Nihal | A full run produces `routing_results.parquet`; unit tests pass |
| M4 | Main experiments (Q1, Q2) | Nitin runs, all review | Q1 table, Q2 table, cost-vs-quality plots |
| M5 | Transfer and failure cases (Q3, Q4) | Together | Transfer results, plus a list of failure cases with examples |
| M6 | Write-up and reproducibility | All | Fresh clone → one command regenerates every table; report written |

## 3. Task list
Keep each row short and put detail under the milestone. The IDs are stable, so refer to tasks by ID in commits and PRs.

### M1–M3 (code done)
| ID | Task | Owner | Status | Evidence |
|---|---|---|---|---|
| T1.1 | Scaffold: cache, ledger, config, splits, tests | Nitin | done |  |
| T1.2 | SemBench survey and loader, 12 filters | Nitin | done | `docs/tasks.md` |
| T1.3 | Jev probe script | Nitin | done | `scripts/probe_jev.py` |
| T1.4 | **Run the Jev probe** and fill in `docs/jev_api.md` and the `jev:` config | Nitin | done | D-13; 8 probe calls to `jev-1.14.0` (~$0.0001); `docs/jev_api.md`; `JevCfg` defaults |
| T2.1 | Scorers (Jev, local LLM, synthetic), calibrators, metrics, reliability plots | Nitin | done |  |
| T3.1 | Router, 4 selectors, 3 baselines, runner | Nitin | done |  |
| T3.2 | Free strong-LLM oracle, perfect-oracle ablation, modeled cost | Nitin | done |  |

### Data collection (needed before M4)
| ID | Task | Owner | Status | Evidence |
|---|---|---|---|---|
| T4.0a | Kaggle pilot (`configs/kaggle_pilot.yaml`) and the oracle gate (`scripts/oracle_report.py`) | Nitin | done (2026-12-05): no strong model passes the gate: 14B, Mistral-24B, Claude Haiku 5.5, Claude Sonnet 5.5 (D-18); Qwen2.5-32B did not load on Kaggle. D-20: human labels = main oracle, Haiku 5.5 = realistic oracle | New labels (D-17), bal. acc. movie_positive / med_skin / med_allergy: 14B 0.869 / 0.806 / 0.965, Mistral-24B 0.860 / 0.778 / 0.864, Haiku 5.5 0.898 / 0.861 / 0.955, Sonnet 5.5 0.905 / 0.827 / 0.975, Jev 0.924 / 0.883 / 0.965 (Kaggle Jev run: 0.849 on med_skin), cheap Qwen 1.5B 0.795 / 0.722 / 0.889. Claude spend incl. the D-19 re-score: Haiku $0.0124, Sonnet $0.2480 (351 in / 7 out tokens per call, 0 refusals). On movie_positive 6 of Sonnet's 12 errors are records where Haiku, Sonnet and Jev all agree against the human label |
| T4.0b | Pin `local.revision` and `strong_local.revision` to the downloaded SHAs | Nitin | done | D-12; SHAs in `configs/kaggle_*.yaml` (`pilot.yaml` was removed in D-16); `tests/test_configs.py` |
| T4.0c | Add Jev scorers to the Kaggle configs once T1.4 is done | Nitin | done | `jev_prob`, `jev_conf` in `configs/kaggle_*.yaml`; notebook reads `JEV_API_KEY` / `JEV_BASE_URL` secrets |
| T4.0d | Full collection (`configs/kaggle_full.yaml`), calibrate, share `outputs.zip` | Nitin | done (2026-12-06, Kaggle): 16,062 pairs per model, 0 Claude refusals, `reproduce.py` on Kaggle | Spend $0.90: Haiku $0.62, Jev $0.28. Main result (label oracle, P = R = 0.9): Jev + fixed thresholds needs 43% of the strong-LLM calls and meets the target on 12/12 filters; Qwen 1.5B needs 100%. Haiku is no better than Jev alone (F1 0.69 vs 0.71), so under the Haiku oracle no setup meets 0.9 |

**T4.0a gate (D-11).** `oracle_report.py` prints `GATE: PASS / FAIL / INCONCLUSIVE`:
- per scenario (movie, medical), the oracle's mean **balanced accuracy** is ≥ 0.85 and beats the cheap model's by ≥ 0.05;
- mean `both_wrong` ≤ 0.05;
- only filters with ≥ 10 positives and ≥ 10 negatives count; a scenario with none is INCONCLUSIVE.

If the gate fails, switch to the alternate oracle (Mistral-Small-24B) and log a decision.

**T4.0a Jev scorer check (D-13).** The same report prints, per base scorer, AUC, balanced accuracy, the share of scores at exactly 0/1, the largest tie and the yes-bias, with `SCORER OK / WARN` against `cheap_raw`. WARN if > 20% of scores are at 0/1, balanced accuracy is below the cheap model's, or AUC is more than 0.05 below it. A WARN does not stop the run: it is a finding for Q1/Q4. Discuss it before the full run.

### M4: Main experiments (Q1, Q2)
| ID | Task | Owner | Status | Evidence |
|---|---|---|---|---|
| T4.1 | `semroute/analysis/tables.py`: Q1 table | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/` |
| T4.2 | Q2 table | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/` |
| T4.3 | Label-efficiency table/plot | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/` |
| T4.4 | Cost-vs-quality curves | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/` |
| T4.5 | Calibration table for the real scorers (from `calibrate.py` output) | Tilak | todo | |
| T4.6 | `scripts/make_report_figs.py`: regenerate all M4 tables and figures from `results/` | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/` |
| T4.7 | Perfect-oracle ablation rows next to the real-oracle rows | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/` |

How each is computed:
- **T4.1 (Q1):** `saved_frac = 1 − oracle_frac` per scorer × selector × target. Mean ± 95% interval over seeds and filters, with `met_rate` next to it. Headline table (D-22): `calls_at_target.csv`, the fewest calls that still meet the target.
  - Main comparison: Jev vs `cheap_raw` vs `cheap_raw_temp`.
- **T4.2 (Q2):** `met_rate` of `fixed_apriori` and `fixed_global` per scorer and target, with Clopper–Pearson CIs.
  - This is the direct calibration test.
- **T4.3:** `saved_frac` and `met_rate` against n for `sample` and `adaptive`.
  - Total oracle calls *including* threshold and calib labels (`oracle_calls`).
- **T4.4:** oracle fraction (x) against F1 vs human labels (y). For each scorer, sweep (lo, hi) on the eval split as an oracle-free *reference frontier*, then overlay each selector's operating points.
  - The frontier is for plots only; selectors never see eval.
- **T4.7:** shows how much of any shortfall comes from the oracle's own errors. Under D-20 the label-oracle rows are the main results and the Haiku rows are the comparison.

### M5: Transfer and failure cases (Q3, Q4)
| ID | Task | Owner | Status | Evidence |
|---|---|---|---|---|
| T5.1 | Leave-one-filter-out results from `fixed_global` (already in the runner) | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/tables_m5.md` |
| T5.2 | Category transfer matrix | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/tables_m5.md` |
| T5.3 | Failure buckets | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/tables_m5.md` |
| T5.4 | Failure examples | Nitin | done (tables on the T4.0d data, 2026-12-07) | dry run -> `results/dryrun/report/tables_m5.md` |
| T5.5 | (Stretch) extra rare or ambiguous dataset: GoEmotions (D-21) | Nitin | done (2026-12-08, Kaggle): 8,000 pairs per model, 0 Claude refusals; spend $0.42 (Haiku $0.28, Jev $0.13); 16-filter tables built offline with `configs/full16.yaml` (D-23) | Full run (label oracle, P = R = 0.9): over all 16 filters the cheapest Jev setup is `fixed_global` at 49% of the strong-LLM calls (met on 15/16 filters, `emo_anger` misses); Qwen still needs 100%. Jev's no-label `fixed_apriori` meets the target on 12/12 SemBench filters but only 1/4 GoEmotions filters (gratitude): precision falls to 0.80–0.90 on admiration, anger, disappointment. Pilot (4 × 300, $0.06): bal. acc. Jev / Haiku: gratitude 0.863 / 0.855, admiration 0.830 / 0.730, anger 0.756 / 0.719, disappointment 0.768 / 0.548 (anger and disappointment have 7 positives each); Jev AUC 0.80–0.97, 0 refusals |
| T5.6 | (Stretch, only if time allows) second cheap open model as another `cheap_raw` baseline | — | todo | D-16 |

How each is done:
- **T5.1:** report `met_rate` and `saved_frac` on the held-out filters.
- **T5.2:** fit global thresholds on one category's thresh splits and test on the other's eval splits. Categories: factual (medical) and subjective (movie).
  - New: `semroute/experiments/transfer.py`.
  - Caveat: category is confounded with dataset (`docs/tasks.md`).
- **T5.3:** group results by selectivity (the rare 4.2% filters vs the rest) and by vagueness (`movie_enthusiastic` / `movie_harsh`; the grouped medical filters are no longer tagged vague, D-17). Vagueness follows the filter tags in `semroute/data/sembench.py` (D-10).
- **T5.4:** pull records with |logit| large but wrong, per scorer, for the report.
- **T5.5:** scope rule in D-1.
- **T5.6:** the proposal says "other inexpensive models"; one local cheap model plus its calibrated variants covers the comparison. A second model is only added after M5, on the same prompt and splits (D-16).

### M6: Write-up and reproducibility
| ID | Task | Owner | Status | Evidence |
|---|---|---|---|---|
| T6.1 | One-command reproduce (`scripts/reproduce.py` or Makefile) | Nitin | done | `scripts/reproduce.py`; dry run end to end, collect runs `--offline` (no model calls) |
| T6.2 | Reproducibility check | Nitin | done (2026-12-07): on the laptop, `reproduce.py configs/kaggle_full.yaml --skip-collect --verify` gives the same routing decisions as Kaggle; 4 of 19 files differ only in `oracle_usd` / `cheap_usd` (+0.006%), because the local ledger also holds the 300 pilot Haiku calls | `reproduce.py --verify`: dry run 18/18 CSV/parquet files identical |
| T6.3 | README cleanup | Nitin | done | README rewritten as a user guide (questions → outputs, quick start, real run, pipeline, layout) |
| T6.5 | Cost and runtime table (proposal 4.6: total $ incl. cheap-model calls; runtime per query) | Nitin | done (code; needs T4.0d data) | D-14; `report/cost.csv`; `tests/test_jev_cost.py` |
| T6.4 | Final report | All | done (2026-12-09): ACM sigconf, 8 pages, 16-filter results; slides with speaker notes | `report/main.tex` (build: `tectonic main.tex`), `report/make_figures.py`, `presentation/` |

- **T6.1:** cache → calibrate → experiments (both oracle modes) → figures. No model calls when the cache is complete.
- **T6.2:** delete `results/`, rerun, and compare the tables for the same seeds.
- **T6.4** must state:
  - the oracle deviation (D-4, D-5);
  - that the adaptive guarantee is approximate;
  - the category/dataset confound;
  - the CIs on the rare filters.

## 4. Decision log
Newest first. Never delete an entry; supersede it with a new one.

Format: `D-n · YYYY-MM-DD · who · decision — why. Supersedes: …`

- **D-24 · 2026-12-08 · Nitin** · **The report leads with all 16 filters (`full16`).** Main tables come from `results/full16_labeloracle/report/` (Haiku-oracle comparison: `results/full16/report/`). The 12-filter SemBench run (`kaggle_full`) is reported as a breakdown, not the headline. Framing: (1) over 16 filters Jev needs 49% of the strong-LLM calls with `fixed_global` (met on 15/16), Qwen 100%; (2) on SemBench alone Jev's no-label `fixed_apriori` is enough (42%, 12/12); (3) on GoEmotions `fixed_apriori` misses precision on 3/4 filters (Q4). — GoEmotions was added to test whether the result holds outside SemBench and to separate category from dataset in Q3; leading with the 12 filters after seeing the 16 would hide the part that broke. The report must say GoEmotions is outside SemBench. Resolves the "Which run leads the report" open question.
- **D-23 · 2026-12-08 · Nitin** · **When merging a Kaggle cache, the Kaggle answers win.** The GoEmotions Kaggle run re-asked the 2,400 (record, model) pairs the laptop pilot had already asked. Merging kept every new row; for those 2,400 keys the Kaggle answer replaced the laptop one. The 796 replaced laptop answers are kept in `data/emotions_pilot_answers.sqlite` (gitignored). The ledger keeps both runs' calls. — Jev is not deterministic: 782 of 1,200 repeat answers differ (mean |Δ `noul`| 0.011, max 0.11), and Haiku flipped 14 of 1,200. With the Kaggle answers, `full16`'s GoEmotions score tables equal the `kaggle_emotions` run exactly. Cost: `emotions_pilot` no longer reproduces from the main cache.
- **D-22 · 2026-12-08 · Nitin** · **Lead Q1 with "strong-LLM calls needed to meet the target", from the human-label report.** `make_report_figs.py` and `make_m5_report.py` take `--oracle-mode human_labels` and then write the full M4/M5 report to `results/<name>_labeloracle/report/`; `reproduce.py` builds both reports. New table `calls_at_target.csv` (`tables.calls_at_target`): per scorer × target, the cheapest setup (any selector, any label budget, cheap_only or oracle_all) with met rate ≥ 0.9, and its calls relative to oracle-all, labels included; `none` if nothing meets it. — calls skipped alone rewards setups that miss the target (raw Qwen with fixed thresholds skips 82% of calls and never meets P = R = 0.9). The pick is made on the same eval results, so it is a summary of the grid, not a tuned method; the report must say so. Resolves the "Label-oracle report" open question.
- **D-21 · 2026-12-07 · Nitin** · **Add GoEmotions as a second dataset (T5.5).** Four filters on 2,000 comments sampled (seed 0) from the GoEmotions test split (google-research commit `7951440`, Apache-2.0, checksum-verified): `emo_gratitude` (6.8%), `emo_admiration` (9.7%), `emo_anger` (3.5%, rare) and `emo_disappointment` (2.8%, rare and vague). The label is the emotion set that at least 2 of 3 raters agreed on; each condition adds a short definition of the emotion. All four are subjective. `load_tasks()` without a filter list still returns only the 12 SemBench filters, so `kaggle_full` and `dryrun` are unchanged. Configs: `emotions_pilot.yaml` (laptop, 4 × 300), `kaggle_emotions.yaml` (Kaggle, 8k pairs, ≈ $0.45), `full16.yaml` (all 16 filters, offline from the two caches). — all four subjective SemBench filters come from the movie reviews, so Q3's factual-vs-subjective split was the same as movie-vs-medical; a second subjective dataset separates the two. GoEmotions over SemBench ecomm: ecomm is factual (it would not fix the confound), needs a Kaggle account download, and its labels are written in the product name. It is outside SemBench, which the report must say. Started before M5's write-up at Nitin's request; supersedes the "only after M5" part of D-16 for T5.5.
- **D-20 · 2026-12-05 · Nitin** · **Strong LLM for the full run: the human labels are the main oracle; Claude Haiku 5.5 is the realistic one.** The main Q1–Q4 results come from `run_experiment.py --oracle-mode human_labels` (`results/kaggle_full_labeloracle/`); the same grid with Haiku's answers as the oracle (`results/kaggle_full/`) is reported next to it, with `*_vs_oracle` columns. `configs/kaggle_full.yaml` now uses `strong_provider: anthropic`, Haiku 5.5, thinking off, no fallback (the pilot settings), priced from measured tokens (≈ $0.65 for ~16k calls; Jev ≈ $0.30). The notebook reads `ANTHROPIC_API_KEY` as a secret and installs the `oracle` extra. The 14B pilot stays only to reproduce the D-11 result. — no strong model passed the gate (D-11, D-18): none is significantly better than Jev on 100 records (McNemar p ≥ 0.12), and on the records a router would send on (`jev_prob` 0.2–0.8) Jev's own cut-off beats Haiku and Sonnet on `movie_positive`. Part of that is label noise: the movie label is the critic's overall verdict, the text a one-line quote. A label oracle measures routing itself; Haiku shows what a real paid oracle adds or costs. Haiku over Sonnet: same accuracy in the pilot at 1/20 of the price. Supersedes D-5 (14B as strong LLM) and the gate-must-pass part of D-11; D-7's ablation becomes the main result.
- **D-19 · 2026-12-05 · Nitin** · Movie review text is HTML-unescaped when loaded (`html.unescape` in `semroute/data/sembench.py`): 266 of the 2,000 reviews had entities such as `&#44;` and `&apos;`, and one pass clears all of them. Medical texts have none. Labels do not change. — every model saw the same messy text, so earlier comparisons were fair, but the prompts should read like real text. It changes 21 of the 100 pilot movie prompts, so their cached answers are not reused; the pilot was re-scored after it ($0.02); Haiku and Sonnet swapped places on movie_positive (0.898 / 0.905), nothing else moved.
- **D-18 · 2026-12-05 · Nitin** · **Pilot a paid Claude oracle.** Run the same 300 pilot records (`kaggle_pilot` filters, D-17 wording) through Claude Haiku 5.5 (`configs/claude_pilot_haiku.yaml`, thinking off, ≈ $0.02) and Claude Sonnet 5.5 (`configs/claude_pilot_sonnet.yaml`, thinking off via `between_tools`, server-side refusal fallback, ≈ $0.30), judged by the D-11 gate against Jev (`oracle_report.py --cheap jev_prob`). Code: `semroute/oracle/anthropic.py` (structured `{"match": bool}` answer; refusals, truncation and bad JSON flagged, never guessed; cached; ledger cost "measured"). The key lives in `.env` as `ANTHROPIC_API_KEY`. If one passes, the full run uses the cheapest passing model (Haiku ≈ $1; Sonnet ≈ $9–22 via Batch) after a team OK on that spend. — both free strong models (14B, Mistral-24B) are weaker than Jev on the gated filter, so routing Jev's unsure records to them cannot help; Qwen2.5-32B did not load on the free GPU. The alternative (human labels as the oracle, D-7) stays as the ablation either way. Pilot spend agreed by Nitin; team OK still to confirm. Supersedes the "no new paid component" part of D-16 and the $0-oracle part of D-13 for the strong LLM only.

- **D-17 · 2026-12-05 · Nitin** · The grouped medical filters name their diseases: `med_skin` = "one of these skin diseases: acne, psoriasis, impetigo, a fungal infection or chicken pox", and likewise for `med_respiratory`, `med_fever_infection` and `med_digestive`. Their labels (the diagnosis) do not change. They are no longer tagged `vague`, so the Q4 vagueness bucket is `movie_enthusiastic` and `movie_harsh`. — the open wording ("a skin condition") did not match the labels: in the laptop pilot 14 of Jev's 17 `med_skin` errors were records that do describe skin symptoms (drug reaction, allergy, dengue rash) but have a non-skin diagnosis. With the new wording (same 100 records, $0.0018) Jev's false positives fell from 14 to 1, AUC from 0.903 to 0.956, balanced accuracy from 0.831 to 0.883. A filter whose question and label disagree measures our mapping, not the models, and it also made the medical part of the T4.0a gate unpassable for any oracle. Supersedes the vagueness part of D-10.
- **D-16 · 2026-12-03 · Nitin** · **Scope freeze.** No new scope until the write-up: no new routing or threshold method, no new infrastructure (Spark, databases), no new paid component. A second cheap open model (T5.6) and extra datasets (T5.5) are stretch goals, started only after M5. If free GPU time runs short, shrink the grid (fewer seeds or targets) rather than drop filters or scorers, and log it. The unused paid-oracle code and the redundant `configs/pilot.yaml` were dropped. — the research questions are covered by the current code; the remaining risk is running it on real data, not missing features. Supersedes the optional paid-oracle part of D-4.
- **D-15 · 2026-12-02 · team (Nitin, Tilak, Nihal)** · The team approves the Jev spend: about $0.30 for the full run (laptop pilot $0.005 already spent). Everything else stays $0. — confirms D-13, which was pending team sign-off. Supersedes the "team to confirm" note on D-13.
- **D-14 · 2026-12-02 · Nitin** · Dollar and runtime columns cover the whole query (proposal 4.6): `cheap_calls` = eval records + threshold labels + calib labels; `cheap_usd` = cheap_calls × per-call price (Jev: its token price × mean ledger tokens, "measured"; local cheap model: `cheap_reference_price` × tokens, "modeled", a placeholder until checked); `total_usd` = cheap_usd + oracle_usd; `latency_total_s` = cheap scorer on eval + oracle on routed records. New `report/cost.csv`. `frontier.csv` is written even with `--no-plots`. — the old `cheap_usd` read only a per-call price, so token-priced Jev showed $0 and the local cheap model was free while the oracle was priced: total $ was not comparable. Call counts stay the primary cost metric (D-8).
- **D-13 · 2026-12-02 · Nitin (team to confirm)** · Jev comes from the TypeSafe API directly (`https://api.typesafe.ai/v1/systemone`), pinned to `jev-1.14.0`. **Jev is the one paid component** (about $0.042 per 1M input tokens: pilot < $0.01, full run ≈ $0.30); everything else stays $0. One call per record asks two questions about the shared prompt: `noul` → `jev_prob` (P(yes)), and a yes/no `choice` → `jev_conf`, whose `confidence` is a margin 2·P(chosen) − 1, converted back to P(match) (new field kind `margin`). The pilot adds a scorer check (ties at 0/1, AUC, balanced accuracy vs `cheap_raw`). — Jev is the treatment arm of Q1–Q3, so the project cannot answer its question without it; the probe (`docs/jev_api.md`) showed the confidence is not P(match) or P(chosen) and that scores are rounded to 2 decimals. Narrows D-4 ("no paid LLM APIs") to everything except Jev.
- **D-12 · 2026-12-02 · Nitin** · Model revisions are pinned *before* the first GPU run, to the current Hugging Face commit SHAs: Qwen2.5-1.5B-Instruct `989aa798…`, Qwen2.5-14B-Instruct `cf98f3b3…`, alternate Mistral-Small-24B-Instruct-2501 `8f4e4ef3…` (full SHAs in the configs). — pinning after the download (the old T4.0b wording) risks the pilot and the full run loading different weights; the revision is part of the cache key.
- **D-11 · 2026-12-02 · Nitin** · The T4.0a oracle gate is automated and uses **balanced accuracy**: per scenario, oracle ≥ 0.85 and ≥ cheap + 0.05; mean both_wrong ≤ 0.05; only filters with ≥ 10 positives and ≥ 10 negatives count. The pilot becomes 3 filters × 100 records (`movie_positive`, `med_skin`, `med_allergy`; `med_skin` added so the medical scenario has enough positives). — the old rule compared plain accuracy, and the old pilot (`med_allergy`, 50 records, ~2 positives) could not tell a useful oracle from "always no" (95.8% accurate); F1 fails the same way on `movie_positive` ("always yes" F1 0.85). Thresholds are a starting point; the team may revise them before the pilot runs. Supersedes the T4.0a "clear margin" wording.
- **D-10 · 2026-12-02 · Nitin** · M5 definitions. (1) Category transfer (T5.2) always excludes the test filter from the source set, so source = test category is leave-one-out within the category and source `all` equals `fixed_global`. (2) The T5.3 vagueness bucket uses the `vague` tags in `semroute/data/sembench.py`: `med_skin`, `med_respiratory`, `med_digestive`, `movie_enthusiastic`, `movie_harsh`. `med_fever_infection` counts as crisp because its condition names the diseases. — one definition in code, no leakage of the test filter.
- **D-9 · 2026-12-01 · Nitin** · Commits and PRs list only the teammates who wrote them as authors — the team wants a clean contributor list.
- **D-8 · 2026-12-01 · Nitin** · The cost metric is **oracle call counts**. Dollars are "modeled": a hosted reference price × measured tokens, $0.20/$0.20 per 1M for Qwen2.5-14B on Fireworks, to be verified — real spend is $0, and Q1 is defined on calls.
- **D-7 · 2026-12-01 · Nitin** · Add the perfect-oracle ablation (`--oracle-mode human_labels`) — it bounds the effect of using a weaker open oracle.
- **D-6 · 2026-12-01 · Nitin** · Run models on free Kaggle (T4 ×2) or Colab GPUs via `notebooks/kaggle_collect.ipynb` — there is no local GPU and no budget.
- **D-5 · 2026-12-01 · Nitin** · Strong LLM = `Qwen/Qwen2.5-14B-Instruct`, 4-bit, yes/no logits. Alternate: `mistralai/Mistral-Small-24B-Instruct-2501` if the pilot gate fails — free, fits a T4, and the alternate is a different model family from the cheap Qwen. Deviates from the proposal's "top-tier model"; the report must say so. Supersedes D-3.
- **D-4 · 2026-12-01 · Nitin** · **$0 budget: no paid LLM APIs.** The Claude oracle stays as optional code and is never run without team OK — the team will not pay for API calls.
- **D-3 · 2026-11-30 · Nitin** · Strong LLM = Claude Sonnet 5.5 — *superseded by D-5.*
- **D-2 · 2026-11 · Nitin** · 12 SemBench text filters (movie ×4 subjective, medical ×8 factual) with human labels; ecomm deferred — these are the only text filters with ground truth in the repo (`docs/tasks.md`).
- **D-1 · 2026-11 · team** · Scope follows the proposal exactly. Timeline is ignored; order is kept. No new routing algorithm. Extra datasets only "if time allows".
- **D-0 · 2026-11 · team** · Cheap model = local open LLM (`Qwen/Qwen2.5-1.5B-Instruct`) scored from yes/no logits; strong LLM pluggable — full logits give a real P(yes) for calibration.

## 5. Open questions
Each needs an owner or a decision.

- **Jev (D-13, D-15):** the team approved the Jev spend (≈ $0.30 total, D-15). Format, fields, price and latency are settled (`docs/jev_api.md`). The laptop pilot (`configs/jev_local_pilot.yaml`, 300 records, $0.005) answered the tie question: `jev_prob` is fine (AUC 0.90–0.95, no exact 0/1), `jev_conf` puts 43–70% of records at exactly 0/1 (WARN). New open point: on `med_skin` only 63–72% of records Jev scores ≥ 0.9 are positive, so `fixed_apriori` will likely miss P* = 0.9 there; the disease → group mapping explained most of it (D-17).
- **Cheap-model reference price (D-14):** `cheap_reference_price` is an unverified placeholder; set it from a real host listing before reporting any dollar figure.
- **The strong LLM (T4.0a):** settled by D-20 (human labels main, Claude Haiku 5.5 realistic). Still open: whether the report keeps the D-11 gate numbers as a finding ("no strong model beats Jev against these labels") or only in the appendix.
- **The medical filters may be too easy** (templated text). In the full run Jev's AUC is 0.97–1.00 on 5 of 8 medical filters. Reported as a limitation; T5.5 adds GoEmotions (D-21), not ecomm.
- **Who owns which unassigned task** in §3.
