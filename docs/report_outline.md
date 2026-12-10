# Final report outline (T6.4)

The structure follows the proposal (§1–§6) and maps each section to the generated output that
feeds it, so the report can be filled in as soon as the real results exist. Everything below
comes from `python scripts/reproduce.py configs/full16.yaml`: all 16 filters (12 SemBench + 4
GoEmotions), built offline from the merged `kaggle_full` and `kaggle_emotions` caches. The
report leads with these 16 filters (D-24); the 12-filter SemBench run
(`results/kaggle_full_labeloracle/`) is a breakdown. Main results (human labels as the oracle,
D-20) are under `results/full16_labeloracle/`; the Claude Haiku 5.5 oracle results are under
`results/full16/`. Both folders have the same `report/` tables (D-22); paths below are relative
to either. Use the `_labeloracle` folder for the main tables; the ablation table is only in
`results/full16/report/`. Dry-run numbers must never appear in the report.

Owners follow the proposal: one main writer per section, another member reviews it.

## 1. Introduction (≈ ½ page)
- Semantic filters, why strong-LLM calls dominate cost, routing as the fix.
- The question: does Jev's calibration buy fewer strong-LLM calls and less tuning than a
  cheap LLM used as is, or calibrated by us?
- Contributions: the comparison under LOTUS- and BARGAIN-style selection; the fixed-threshold
  test (Q2); transfer (Q3); failure cases (Q4); a reproducible pipeline.

## 2. Related work (≈ ½ page)
LOTUS [1], BARGAIN [2], Abacus [3], proxy models [4], LTS [5], SUPG [6], SemBench [7],
Jev [8], temperature scaling [9] (reference list in the proposal). Key point from the
proposal: the fair comparison is Jev against a cheap model *we* calibrate.

## 3. Setup
### 3.1 Models
| Role | Model | Notes |
|---|---|---|
| Cheap | Qwen2.5-1.5B-Instruct | P(yes) from next-token logits |
| Cheap, calibrated | same + temperature / Platt / isotonic | fit on calib split only |
| Jev | `jev-1.14.0` (TypeSafe API): `jev_prob` = `noul` P(yes); `jev_conf` = `choice` confidence (a margin, 2·P − 1) mapped to P(match) | `docs/jev_api.md`, D-13; paid (Claude Haiku, the realistic oracle, is the other paid part, D-20) |
| Strong (oracle) | Main: human labels. Realistic: Claude Haiku 5.5, thinking off | D-20; pilots of 14B, Mistral-24B, Haiku 5.5, Sonnet 5.5 in D-11/D-18 |

**Must state (D-18, D-20):** the proposal planned a "top-tier" strong LLM. We piloted open 14B
and 24B models and Claude Haiku 5.5 and Sonnet 5.5; none was significantly better than Jev
against the human labels, partly because the movie labels judge the whole review while the
text is a one-line quote. So the main results use the human labels as the oracle and Haiku
is the realistic comparison. Give the pilot table and that reason. Pinned revisions: D-12.

### 3.2 Router and threshold selection
Two-threshold router; routing on log-odds. Selectors: `fixed_apriori`, `fixed_global`,
`sample` (LOTUS-style), `adaptive` (simplified BARGAIN-style).
**Must state:** the adaptive guarantee is approximate (Clopper–Pearson fixed-sequence tests at
δ/2 per side, batched sampling, early stop; README design rule 7).

### 3.3 Data, splits and metrics
- 16 filters: 12 SemBench (`docs/tasks.md`) and 4 GoEmotions (D-21, outside SemBench); 20/20/60 calib/thresh/eval, targets
  {(0.8,0.8), (0.9,0.9), (0.95,0.9), (0.9,0.95)}, label budgets n ∈ {50,100,200,500}, 10 seeds.
- Quality vs human labels; agreement with the oracle separately.
- Cost: strong-LLM calls (routed + threshold labels + calib labels). Dollars are modeled
  (D-8); actual spend $0.
- Intervals: t-interval over filters for means; Clopper–Pearson for met rates.

## 4. Calibration of the cheap scorers (T4.5, Tilak)
- Source: `calibration_summary.csv`, `calibration_fits.csv`, `reliability/*.png`.
- Table: ECE and Brier per scorer (raw, temp, platt, iso, Jev) per filter or averaged.
- One reliability figure per scorer.

## 5. Results
### 5.1 Q1: strong-LLM calls avoided at a fixed target
- Source: `report/calls_at_target.csv` (headline: fewest calls that still meet the target,
  D-22), `report/q1.csv`, `report/q1_paired.csv`, `report/frontier_P*_R*.png`.
- Say that `calls_at_target` picks the best setup on the reported results (a summary of the
  grid, not a tuned method).
- Main comparison: Jev vs `cheap_raw` vs `cheap_raw_temp` (paired table, same filters,
  targets, n and seeds).
- Always show `met_rate` next to `saved_frac`: savings that miss the target do not count.
- Headline (D-24): 16 filters, then the SemBench-only number from
  `results/kaggle_full_labeloracle/report/calls_at_target.csv` as a breakdown.

### 5.2 Q2: fixed thresholds without tuning
- Source: `report/q2.csv`.
- `met_rate` of `fixed_apriori` and `fixed_global` per scorer and target, with CIs. This is
  the direct calibration test. Split by dataset: `fixed_apriori` holds on SemBench but not on
  GoEmotions (Jev over-says yes; cross-reference 5.6). Recall (README design rule 8): monotone recalibration cannot change
  `sample`/`adaptive`, so calibration only shows up here.

### 5.3 Label efficiency
- Source: `report/label_efficiency.csv`, `report/label_efficiency_P*_R*.png`.
- Total strong-LLM calls (`calls_rel`, labels included) and met rate against n.

### 5.4 Q3: transfer to unseen filters
- Source: `report/lofo.csv`, `report/lofo_per_filter.csv`, `report/transfer.csv`.
- Leave-one-filter-out, then factual ↔ subjective transfer (D-10: the test filter is never
  in the fitting set).
- **Must state:** category is confounded with dataset (all subjective filters are movie
  reviews, all factual ones medical).

### 5.5 Perfect-oracle ablation
- Source: `report/ablation.csv`.
- How much of any shortfall comes from the oracle's own errors (`met_gap`).

### 5.6 Q4: where it breaks
- Source: `report/failure_buckets.csv`, `report/failure_examples.csv`.
- Rare (4.2%) vs common filters; vague vs crisp (D-10 tags).
- Two to four confidently wrong examples with their text, per scorer.
- **Must state:** rare filters have about 30 eval positives; report their CIs.

### 5.7 Runtime and cost
- Source: `report/cost.csv` (D-14): `cheap_usd`, `oracle_usd`, `total_usd`, `usd_per_1k`,
  `latency_total_s`, `runtime_rel` (vs oracle-all), with the cost basis of each price.
- Jev's dollars are measured (real tokens × its price); the local models' are modeled at
  hosted reference prices. Say which is which; free-GPU latency depends on hardware.

## 6. Discussion and limitations
Checklist; each item must appear:
- [ ] Human labels as the main oracle, Haiku as the realistic one (D-18, D-20), and why no strong model beat Jev.
- [ ] Adaptive selector's guarantee is approximate.
- [ ] Category/dataset confound in Q3, and how GoEmotions (D-21, outside SemBench) reduces it.
- [ ] Wide intervals on the rare filters.
- [ ] Grouped medical labels depend on our disease → group mapping (`docs/tasks.md`).
- [ ] Medical texts may be templated, so accuracy can hit a ceiling.
- [ ] Jev fields and their meaning (`docs/jev_api.md`), provider and pinned version.
- [ ] Dollars: Jev's are real and measured (≈ $0.30 total); the open models' are modeled, not spent.
- [ ] Jev scores are rounded to 2 decimals (ties); `jev_conf`'s confidence is a margin, not a probability (`docs/jev_api.md`).

## 7. Reproducibility
- One command: `python scripts/reproduce.py configs/full16.yaml` (collects offline from the
  merged `kaggle_full` + `kaggle_emotions` caches; D-23); `--verify` result (T6.2).
- Pinned SemBench commit and model revisions; seeds; cache keyed on model, prompt and params.

## Appendix
Per-filter tables (`report/lofo_per_filter.csv`, per-filter rows of `routing_results.parquet`),
full failure-example list, config files used.
