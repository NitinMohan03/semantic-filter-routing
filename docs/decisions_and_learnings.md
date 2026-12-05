# Decisions and learnings

This is my running story of how we built this project: what we decided, why, what went wrong,
and what we learned from it. I keep it so I can explain the project from start to finish
without digging through commits. `docs/PLAN.md` §4 is the formal decision log (D-0, D-1, …).
This file explains those decisions in plain words, and I update it every time we add a
decision, get a new result, or hit a new problem.

---

## The project in one paragraph
A semantic filter asks an LLM a yes/no question about every record, for example "does this
review express a positive opinion?". Asking a strong LLM about every record is slow and
expensive. The usual trick is a **router**: a cheap model scores every record first, the
confident yeses and confident nos are decided right there, and only the unsure middle goes to
the strong LLM. The hard part is choosing the two cut-offs (`lo` and `hi`), because the cheap
model's scores usually don't mean what they say. A "0.9" might be right only 70% of the time.
Our question: **Jev**, a model that is built to give calibrated confidence scores, should make
those cut-offs easier to pick. Does it actually save more strong-LLM calls, and does it need
less tuning per query, compared with a normal cheap LLM, as is or calibrated by us?

The four research questions from our proposal:
- **Q1:** at a fixed precision/recall target, how many strong-LLM calls does Jev save?
- **Q2:** does a simple fixed threshold (no tuning) work for Jev?
- **Q3:** do thresholds learned on some filters carry over to new filters?
- **Q4:** when does it break (rare matches, vague filters)?

---

## Phase 1: Scoping the project (late November)

**We kept the scope exactly as the proposal said (D-1).** It was tempting to design our own
routing algorithm, but that would have mixed two questions together. We reuse two existing
ways to pick thresholds instead: a LOTUS-style one (label a sample, pick the cheapest
thresholds that hit the target) and a BARGAIN-style one (label adaptively, stop when a
statistical test says the target is met). The only thing we vary is **the cheap model and its
calibration**. That keeps the comparison fair: any difference comes from the scores, not
from a cleverer router.

**The cheap baseline is a small open model scored from its logits (D-0).** We use
`Qwen2.5-1.5B-Instruct` and read P(yes) straight from its next-token probabilities. A model
that just answers "yes" or "no" in text gives no score to calibrate; logits give a real number.

**Data: 12 filters from SemBench (D-2).** We surveyed every SemBench scenario
(`docs/tasks.md`). Only the movie reviews and the medical symptom texts had text filters
*with* human labels already in the repo. From those we built 12 filters:
- 4 movie filters (subjective: positive, negative, enthusiastic, harsh);
- 4 medical filters on single diseases (factual and rare, 4.2% positives each);
- 4 grouped medical filters (vaguer: skin, respiratory, fever/infection, digestive).

Some of these we derived ourselves (for example "enthusiastic" = original score ≥ 0.8), so
the report keeps SemBench's own queries and our derived ones apart. The e-commerce scenario
needed a separate download, so it was pushed to "only if time allows".

---

## Phase 2: Choosing the strong LLM with no budget (Nov 30 – Dec 1)

**First plan: a paid top-tier API model as the strong LLM (D-3).** That is what the
proposal said, and I wrote the code for it.

**Then we hit the budget (D-4).** The team decided we would not pay for LLM API calls. This
was the biggest pivot of the project. A strong LLM labelling ~16,000 (filter, record) pairs
with a top model would have cost real money we did not have.

**New strong LLM: `Qwen2.5-14B-Instruct` in 4-bit, running for free (D-5, D-6).** It fits on
the free T4 GPUs on Kaggle and Colab, which we run through `notebooks/kaggle_collect.ipynb`.
If it turns out too weak, the backup is `Mistral-Small-24B`, a different model family from
our cheap Qwen, so the two models don't share the same blind spots.

This is a **known deviation from the proposal**, and the final report has to say it openly.
To measure how much it matters, we added:

**A perfect-oracle ablation (D-7).** We rerun every experiment with the human labels standing
in for the strong LLM. If our conclusions hold under both, the weaker oracle is not what
drives them.

**Cost is counted in strong-LLM calls, not dollars (D-8).** Our real spend on the strong LLM is
$0, so a dollar number would be made up. Call counts are honest, and they are exactly what Q1
asks about. We still print "modeled" dollars (a hosted price for the same model × the tokens
we measured), clearly labelled as modeled.

---

## Phase 3: Building the pipeline (Nov 30 – Dec 2)

The main design idea is **"score once, route offline"**. Every model sees every record exactly
once, all answers go into a SQLite cache, and every experiment after that just replays the
cache. Running models is the slow, costly part; the routing experiments (thousands of
combinations of filter × scorer × selector × target × seed) then run on a laptop in about a
minute.

Rules we set while building it, and why:
- **Same prompt for every model.** One function (`render_prompt`) builds the text, so the
  cheap model, the strong LLM and Jev all see exactly the same thing. Otherwise a difference
  could come from the prompt instead of the model.
- **Strict splits.** Each filter is split 20/20/60 into calib / thresh / eval. Calibrators only
  see calib, thresholds are only picked on thresh, and results are only measured on eval. If
  the same records were used for tuning and testing, every method would look better than it is.
- **Paired comparisons.** Every scorer gets the *same* random labelled sample for a given
  (filter, budget, seed). Then a difference between Jev and Qwen can't be luck of the draw.
- **Everything is reproducible.** `scripts/reproduce.py` rebuilds every table from the cache,
  with an offline guard: if anything would need a new model call, it stops instead of calling.
  `--verify` deletes the results, reruns everything and checks every file comes out identical.

**A finding that came out of building it:** the LOTUS-style and BARGAIN-style selectors only
care about the *order* of the scores, not their values. Temperature scaling, Platt scaling and
isotonic regression never change the order. So calibrating the cheap model cannot change those
two selectors' results at all. Calibration only matters for **fixed** thresholds, which is
exactly what Q2 tests. This made the study sharper: Q1 is really about ranking quality, Q2 is
about calibration.

**Synthetic results, to check the pipeline:** on fake scorers with known calibration (200
seeds, target precision = recall = 0.9):

| Selector | Missed the target | Share sent to the strong LLM |
|---|---|---|
| BARGAIN-style (adaptive) | 2.5% | 52% |
| LOTUS-style (sample) | 75% | 22% |

The adaptive method is safe but expensive; the sample method is cheap but misses the target
most of the time. That trade-off is what the literature predicts, so the pipeline behaves.

**Definitions for Q3 and Q4 (D-10).** For transfer, the test filter is always left out of the
filters the thresholds are learned from, so nothing leaks. "Vague" filters are tagged in one
place in the code, so every table uses the same definition.

---

## Phase 4: Making the pilot honest (Dec 2)

Before spending hours of free GPU time on the full run, we run a small pilot to check the
14B model is actually better than the cheap one.

**My first pilot check was broken (D-11).** It compared plain accuracy on one rare medical
filter with 50 records, which had about 2 positive records. A model that always says "no" is
95.8% accurate on a 4.2% filter, so the check could never fail a useless oracle. F1 has the
same problem the other way: "always yes" gets F1 0.85 on the positive-review filter.

The fix: the gate now uses **balanced accuracy** (the average of accuracy on positives and on
negatives), only counts filters with at least 10 positives and 10 negatives, and prints
PASS / FAIL / INCONCLUSIVE. The pilot grew to 3 filters × 100 records so it has enough positives
to say anything.

**Pin model versions before the first run, not after (D-12).** Models on Hugging Face can be
updated under the same name. We pinned each model to an exact commit hash, so the pilot, the
full run and any rerun use the same weights. The version is part of the cache key, so
changing it would re-score everything.

---

## Phase 5: Getting Jev in (Dec 2)

**Jev is the one thing we pay for (D-13, D-15).** Without Jev there is no project: it is the
thing we are testing. It turned out to be cheap: about $0.042 per million input tokens, so the
full run costs about **$0.30**. The team approved that spend, and everything else stays at $0.

**I probed the API before wiring it in.** Eight test calls (about $0.0001) taught us things we
would have got wrong otherwise:
- one call can ask two questions about the same record, which gives two scorers:
  `jev_prob` (a direct yes-probability) and `jev_conf` (the confidence of a yes/no choice);
- the "confidence" is **not** a probability. It is a margin, 2 × P(chosen answer) − 1. A
  confidence of 0.04 means "basically a coin flip", not "4% likely". We convert it back to
  P(yes);
- all values are rounded to 2 decimals, and the yes/no question often returns exactly 0 or 1,
  so many records tie.

Full notes are in `docs/jev_api.md`.

**Counting the whole cost (D-14).** Our first cost table priced the strong LLM but treated the
cheap scorers as free, which made Jev look like it cost nothing. Now the cost of a query
includes the cheap scorer on every record plus the labels, and there is a runtime column too.

**Laptop pilot with Jev only** (300 records, $0.0052, no GPU needed):

| Filter | `jev_prob` AUC | `jev_conf` AUC |
|---|---|---|
| movie_positive | 0.954 | 0.953 |
| med_skin | 0.903 | 0.881 |

What it showed:
- `jev_prob` ranks records well and never hits exactly 0 or 1.
- `jev_conf` puts 43–70% of records at exactly 0 or 1. Those ties hurt any method that needs a
  ranking, so we expect it to do worse in Q1.
- On the vague `med_skin` filter, Jev is overconfident: only 63–72% of the records it scores
  ≥ 0.9 are actually positive. A fixed threshold of 0.9 would likely miss a 0.9 precision
  target there. That is an early hint for Q2 and Q4. Part of it may come from our own
  disease → group mapping rather than from Jev, which we still need to check.

---

## Phase 6: Freezing the scope (Dec 3)

**Scope freeze (D-16).** The code now covers all four research questions. What's left is
running it on real data, not adding features. So:
- no new routing method, no new infrastructure (no Spark or databases; the data fits on one
  machine), no new paid component;
- a second cheap open model and extra datasets are stretch goals, only after M5;
- if free GPU time runs short, we cut seeds or targets, never filters or scorers.

We also deleted code we would never use: the paid strong-LLM integration from Phase 2 and a
duplicate pilot config.

---

## Phase 7: The first real pilot, and a bug in our own labels (Dec 4–5)

**The Kaggle pilot ran** (3 filters × 100 records, about 7 minutes of collection, $0.005 for
Jev). The strong-LLM gate said **FAIL**, and the reason surprised me: the free 14B model is
*worse than Jev*, the cheap model it is supposed to back up.

| Filter | 14B strong LLM | Jev (`jev_prob`) | cheap Qwen 1.5B |
|---|---|---|---|
| movie_positive (balanced accuracy) | 0.869 | 0.924 | 0.795 |
| med_skin (balanced accuracy) | 0.825 | 0.831 | 0.783 |

A router only helps if the strong model is better than the cheap one, so this matters. On the
good side, Jev was the best-calibrated scorer (ECE 0.075 vs 0.177 for the raw cheap model and
0.097 after we calibrated it), which is exactly what our project is about.

**Then I looked at *why* everyone struggled on `med_skin`.** The filter asked whether "the
patient's symptoms indicate a skin condition", but a record only counted as a match if the
diagnosis was one of five diseases. So a patient with "rashes on my back and chest" from a drug
reaction counted as a *no*, and a chicken pox patient who only mentions a fever counted as a
*yes*. Of Jev's 17 mistakes on that filter, 14 were records that really do describe skin
symptoms. The models weren't wrong; our question and our labels disagreed.

**Fix (D-17):** each grouped medical filter now names its diseases ("one of these skin
diseases: acne, psoriasis, impetigo, a fungal infection or chicken pox"). I re-ran Jev on the
same 100 records ($0.0018): false positives fell from 14 to 1 and AUC rose from 0.903 to
0.956. The trade-off is that these filters are no longer "vague", so our vague-filter
comparison (Q4) now rests on the two movie filters.

**Next:** try two bigger free strong models (Mistral-Small-24B and Qwen2.5-32B) on the same
pilot. If none clearly beats Jev, the team decides whether to pay for a top model (we costed
it: about $1 to test, roughly $1–22 for the full run depending on the model).

---

## Mistakes I made and what I learned
- **Check that the question matches the label.** Our "skin condition" filter was labelled by
  diagnosis, so correct answers looked like errors. When every model fails the same records,
  suspect the labels before the models.
- **The "strong" model isn't automatically stronger.** A free 14B model lost to the cheap,
  calibrated one. Measure it before building on it; that's what the pilot is for.

- **Plain accuracy lies on rare classes.** Always look at balanced accuracy and at how many
  positives you actually have before trusting a number.
- **Probabilities can tie when they shouldn't.** A float64 probability rounds to exactly 0 or
  1 once the log-odds pass about ±37, so very confident records all look the same. We route on
  log-odds instead of probabilities.
- **Random seeds can break a comparison.** At first the random sample depended on the scorer's
  name, so each scorer got different labelled records and the comparison was no longer paired.
  Now the seed depends only on (selector, filter, budget, seed).
- **`.gitignore` patterns need anchors.** `data/` (meant for the downloaded data) also silently
  ignored our code folder `semroute/data/`. `/data/` fixed it.
- **Small calibration sets are noisy.** With ~30 positives, a test checking that temperature
  scaling recovers the true temperature failed by chance. I checked the estimate over 20 seeds
  (it's unbiased) and widened the test bounds instead of chasing a fake bug.
- **Scripts need tests too.** A syntax error in one script reached `main` because the tests
  never imported the scripts. Now one test compiles every script.
- **Secrets go in `.env`, never `.env.example`.** I once pasted the real Jev key into the
  tracked example file. I caught it before committing, and now I check that file's diff
  every time.
- **Read an API before trusting its field names.** "confidence" sounded like a probability and
  wasn't. A $0.0001 probe saved us from a wrong scorer.
- **Count every cost, not just the expensive one.** Leaving out the cheap scorer's cost made the
  comparison unfair to the baseline.
- **Practical GPU notes:** the 14B model downloads ~30 GB of weights before 4-bit
  quantization, and a free T4 has no bfloat16, so it runs in float16.

---

## Where we are now (Dec 5)

- All code for Q1–Q4 is written and tested. The dry run reproduces identically.
- The Kaggle pilot ran: the 14B strong LLM failed the gate and is weaker than Jev. The grouped
  medical filters were fixed (D-17).
- **Next:** pilot the free 24B/32B strong models; then pick the strong model (free or paid, a
  team decision), run the full collection (~16k pairs, ~1.8 h), then the real tables and the
  write-up.

---

## How to keep this file up to date
Add to this file whenever:
- a new decision goes into `docs/PLAN.md` §4: add it to the right phase in plain words, with
  its D-number and *why*;
- a run produces results: add the key numbers and what they mean;
- something goes wrong: add it to "Mistakes I made and what I learned";
- the status changes: update "Where we are now".

Write it the way you would explain it to a classmate.
