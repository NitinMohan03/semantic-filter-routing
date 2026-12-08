# SemBench task survey (M1)

Source: [SemBench/SemBench](https://github.com/SemBench/SemBench) (VLDB 2026, arXiv:2511.01716),
pinned at commit `c4b2bcf`. Apache-2.0.

## Which scenarios have text filters with ground truth

| Scenario | Text filter? | Ground truth | Usable now? | Notes |
|---|---|---|---|---|
| **movie** | Yes. Q1–Q4 are all "review is positive" | `scoreSentiment` (Rotten Tomatoes fresh/rotten) for every review | **Yes** | 2,000 reviews, 105 movies, CSV in repo |
| **medical** | Yes. Q1 "symptoms of allergy", Q4 "patients with acne" | `text_diagnosis` for every symptom text (24 diseases × 50) | **Yes** | 1,200 symptom texts, CSV in repo |
| ecomm | Yes. q1 "backpack from Reebok", plus product attributes | Structured catalog columns (brand, articleType, colour, …) | **Later** | Data not in repo; needs Kaggle (`kagglehub`) or a Google Drive tarball that includes images |
| animals | No (image/audio) | n/a | No | |
| cars | No text filter with labels | n/a | No | |
| mmqa | Table/text QA, not row filters | per-question answer lists | No | |

The SemBench prompts are the bare condition. BigQuery's medical prompt adds a "research
evaluation only" disclaimer, so some models may refuse medical prompts. Check this in the pilot.

## Selected filters (12)

`origin = sembench` means the condition is a SemBench query. `derived` means the team wrote
the condition and its labels come from a SemBench label column through a mapping kept in
`semroute/data/sembench.py`. Report the two groups separately.

| id | Condition (prompt text) | Records | Selectivity | Category | Origin |
|---|---|---|---|---|---|
| movie_positive | The review expresses a positive opinion of the movie. | 2,000 | 74.4% | subjective | sembench (Q1–Q4) |
| movie_negative | The review expresses a negative opinion of the movie. | 2,000 | 25.7% | subjective | derived (inverse label) |
| movie_enthusiastic | The reviewer rates the movie very highly (about 4 out of 5 stars or better). | 1,231 | 43.3% | subjective, vague | derived (`originalScore` ≥ 0.8) |
| movie_harsh | The reviewer rates the movie poorly (about 2 out of 5 stars or worse). | 1,231 | 15.6% | subjective, vague | derived (`originalScore` ≤ 0.4) |
| med_allergy | The patient's symptoms indicate an allergy. | 1,200 | 4.2% | factual, rare | sembench (Q1) |
| med_acne | The patient's symptoms indicate acne. | 1,200 | 4.2% | factual, rare | sembench (Q4) |
| med_malaria | The patient's symptoms indicate malaria. | 1,200 | 4.2% | factual, rare | derived |
| med_migraine | The patient's symptoms indicate a migraine. | 1,200 | 4.2% | factual, rare | derived |
| med_skin | The patient's symptoms indicate one of these skin diseases: acne, psoriasis, impetigo, a fungal infection or chicken pox. | 1,200 | 20.8% | factual | derived (acne, psoriasis, impetigo, fungal infection, chicken pox) |
| med_respiratory | The patient's symptoms indicate one of these respiratory illnesses: bronchial asthma, the common cold or pneumonia. | 1,200 | 12.5% | factual | derived (bronchial asthma, common cold, pneumonia) |
| med_fever_infection | The patient's symptoms indicate one of these fever-causing infections: malaria, dengue or typhoid. | 1,200 | 12.5% | factual | derived (malaria, dengue, typhoid) |
| med_digestive | The patient's symptoms indicate one of these digestive disorders: gastroesophageal reflux disease, peptic ulcer disease, dimorphic hemorrhoids or jaundice. | 1,200 | 16.7% | factual | derived (GERD, peptic ulcer, dimorphic hemorrhoids, jaundice) |

`movie_enthusiastic` and `movie_harsh` only use reviews whose `originalScore` parses as a
fraction (e.g. `3.5/4`). Letter grades and missing scores are dropped.

### How this maps to the research questions
- **Q1/Q2 (main results):** all 12 filters.
- **Q3 (transfer):** leave-one-filter-out over all 12. The category split is 4 subjective vs 8 factual.
- **Q4 (failure cases):**
  - Rare matches: the four single-diagnosis filters, at 4.2%. That leaves about 30 positives in a 60% eval split.
  - Vague or subjective conditions: `movie_enthusiastic`, `movie_harsh`, and the grouped medical filters.

## Caveats
- **Few subjective filters.** All 4 come from one dataset (movie reviews), so the
  factual↔subjective transfer result in Q3 mixes up dataset and category. Adding ecomm
  (factual) does not fix that. Say so in the report.
- **Grouped filters name their diseases (D-17).** The labels are the diagnosis, so the
  condition lists the diseases in each group. An open wording ("a skin condition") made records
  with skin symptoms but another diagnosis (drug reaction, allergy, dengue rash) count as wrong
  "yes" answers. Remaining hard cases are records whose text never mentions the group's main
  symptom (for example chicken pox described only by fever and swollen lymph nodes).
- **Possibly too easy.** The symptom texts look like the public Symptom2Disease set and are
  templated. Accuracy may be near ceiling, which leaves little room for routing to show gains.
  The pilot will show this.
- **Small rare-match counts.** With about 30 positives per rare filter, the precision/recall
  estimates have wide CIs. Report Clopper–Pearson intervals.

## Data size (all models score every record once)
- movie: 2,000 × 2 + 1,231 × 2 = 6,462 (filter, record) pairs
- medical: 1,200 × 8 = 9,600 pairs
- **Total ≈ 16k pairs per model.** The pilot (`configs/kaggle_pilot.yaml`, 100 records on 3 filters) times this before the full run.

## Extension: GoEmotions (T5.5, D-21)
Source: [google-research/goemotions](https://github.com/google-research/google-research/tree/7951440944924ac61b6e2f9a2a3c715834005c40/goemotions)
(Demszky et al., ACL 2020), commit `7951440`, Apache-2.0. Not part of SemBench.

- **Records:** 2,000 comments sampled with seed 0 from the 5,427-comment test split
  (`test.tsv`, checksum-verified). Comments are short (about 68 characters); 14% contain the
  dataset's `[NAME]` placeholder, kept as is.
- **Labels:** the emotions that at least 2 of 3 raters agreed on (the released test split);
  15% of comments have more than one. Rater agreement on emotions is low, so labels are noisy.
- **Filters (all subjective):**

| Filter | Positives / 2,000 | Tags |
|---|---|---|
| `emo_gratitude` | 136 (6.8%) | |
| `emo_admiration` | 193 (9.7%) | |
| `emo_anger` | 71 (3.5%) | rare |
| `emo_disappointment` | 56 (2.8%) | rare, vague |

- **Why:** a second subjective dataset, so Q3's category split is no longer the same as the
  movie/medical split. Rare and vague emotions add Q4 cases.
- **Size:** 4 × 2,000 = 8,000 pairs per model (`configs/kaggle_emotions.yaml`).

SemBench's ecomm scenario was the other candidate. It was not used: its filters are factual
(no help with the confound), it needs a Kaggle account download, and its labels are written in
the product name.
