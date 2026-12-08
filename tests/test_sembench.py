from pathlib import Path

import pandas as pd
import pytest

from semroute.data import sembench
from semroute.data.sembench import (CORE_FILTERS, EMOTION_FILTERS, FILTERS, _fraction_score,
                                    load_task, load_tasks)


@pytest.fixture
def raw(tmp_path):
    """Tiny synthetic stand-ins for the SemBench CSVs (no network)."""
    pd.DataFrame({
        "id": ["m1"] * 5,
        "reviewId": ["1", "2", "3", "4", "5"],
        "originalScore": ["4/5", "1/4", "B+", None, "3/5"],
        "reviewText": ["great", "awful", "fine&#44; I guess&#46;", "ok", "It&apos;s &quot;decent&quot;"],
        "scoreSentiment": ["POSITIVE", "NEGATIVE", "POSITIVE", "POSITIVE", "NEGATIVE"],
    }).to_csv(tmp_path / "Reviews.csv", index=False)
    pd.DataFrame({
        "symptoms": ["itchy rash", "sneezing", "fever chills", "pimples"],
        "patient_id": [10, 11, 12, 13],
        "symptom_id": [100, 101, 102, 103],
    }).to_csv(tmp_path / "text_symptoms_data.csv", index=False)
    pd.DataFrame({
        "patient_id": [10, 11, 12, 13, 99],
        "text_diagnosis": ["psoriasis", "allergy", "malaria", "acne", "none"],
    }).to_csv(tmp_path / "patient_data_with_labels.csv", index=False)
    # GoEmotions: no header; text, label ids (index into emotions.txt), comment id
    (tmp_path / "goemotions_emotions.txt").write_text(
        "admiration\nanger\ndisappointment\ngratitude\nneutral\n", encoding="utf-8")
    (tmp_path / "goemotions_test.tsv").write_text(
        'Thanks so much, [NAME]!\t3\tc1\n'
        'This is "fine" I guess\t2,1\tc2\n'
        'What a legend\t0\tc3\n'
        'NA\t4\tc4\n', encoding="utf-8")
    sembench._scenario_frame.cache_clear()
    yield tmp_path
    sembench._scenario_frame.cache_clear()


def test_fraction_score():
    assert _fraction_score("3.5/4") == pytest.approx(0.875)
    assert _fraction_score("B+") is None
    assert _fraction_score(None) is None
    assert _fraction_score("3/0") is None


def test_movie_sentiment_labels(raw):
    t = load_task("movie_positive", raw)
    assert {r.id: r.label for r in t.records} == {
        "rev1": True, "rev2": False, "rev3": True, "rev4": True, "rev5": False}
    neg = load_task("movie_negative", raw)
    assert all(a.label != b.label for a, b in zip(t.records, neg.records))
    assert t.query.category == "subjective"


def test_movie_text_html_entities_unescaped(raw):
    text = {r.id: r.text for r in load_task("movie_positive", raw).records}
    assert text["rev3"] == "fine, I guess."
    assert text["rev5"] == 'It\'s "decent"'


def test_score_filters_drop_unparseable(raw):
    t = load_task("movie_enthusiastic", raw)
    assert {r.id: r.label for r in t.records} == {"rev1": True, "rev2": False, "rev5": False}
    harsh = load_task("movie_harsh", raw)
    assert {r.id: r.label for r in harsh.records} == {"rev1": False, "rev2": True, "rev5": False}


def test_medical_join_and_groups(raw):
    t = load_task("med_allergy", raw)
    assert len(t.records) == 4  # patient 99 has no symptom text
    assert {r.id for r in t.records if r.label} == {"sym101"}
    skin = load_task("med_skin", raw)
    assert {r.id for r in skin.records if r.label} == {"sym100", "sym103"}
    assert skin.query.meta["origin"] == "derived"


def test_max_records_is_seeded(raw):
    a = [r.id for r in load_task("med_skin", raw, max_records=2, seed=1).records]
    b = [r.id for r in load_task("med_skin", raw, max_records=2, seed=1).records]
    assert a == b and len(a) == 2


def test_emotion_labels(raw):
    t = load_task("emo_anger", raw)
    assert {r.id: r.label for r in t.records} == {
        "goe_c1": False, "goe_c2": True, "goe_c3": False, "goe_c4": False}
    text = {r.id: r.text for r in t.records}
    assert text["goe_c2"] == 'This is "fine" I guess'  # quotes kept as text
    assert text["goe_c4"] == "NA"                        # not read as a missing value
    assert {r.id for r in load_task("emo_disappointment", raw).records if r.label} == {"goe_c2"}
    assert {r.id for r in load_task("emo_gratitude", raw).records if r.label} == {"goe_c1"}
    assert {r.id for r in load_task("emo_admiration", raw).records if r.label} == {"goe_c3"}
    assert t.query.category == "subjective" and t.query.meta["origin"] == "goemotions"


def test_default_filter_set_is_sembench_only(raw):
    # configs with `filters: []` (kaggle_full, dryrun) must keep scoring the same 12 filters
    assert [t.query.id for t in load_tasks(raw_dir=raw)] == CORE_FILTERS
    assert len(CORE_FILTERS) == 12 and len(EMOTION_FILTERS) == 4


def test_registry_is_consistent():
    assert len(FILTERS) == 16
    for fid, spec in FILTERS.items():
        assert spec.id == fid and spec.condition.endswith(".")


REAL = Path("data/raw/sembench")


@pytest.mark.skipif(not (REAL / "Reviews.csv").exists(), reason="SemBench data not downloaded")
def test_real_data_matches_survey():
    sembench.verify(REAL)
    sembench._scenario_frame.cache_clear()
    tasks = {t.query.id: t for t in load_tasks(raw_dir=REAL)}
    assert len(tasks["movie_positive"].records) == 2000
    assert tasks["movie_positive"].selectivity == pytest.approx(0.7435)
    assert len(tasks["movie_enthusiastic"].records) == 1231
    assert len(tasks["med_allergy"].records) == 1200
    assert tasks["med_allergy"].selectivity == pytest.approx(50 / 1200)
    assert tasks["med_skin"].selectivity == pytest.approx(250 / 1200)
    assert tasks["med_digestive"].selectivity == pytest.approx(200 / 1200)


@pytest.mark.skipif(not (REAL / "goemotions_test.tsv").exists(), reason="GoEmotions not downloaded")
def test_real_emotion_data():
    sembench.verify(REAL)
    sembench._scenario_frame.cache_clear()
    tasks = {t.query.id: t for t in load_tasks(EMOTION_FILTERS, raw_dir=REAL)}
    ids = [r.id for r in tasks["emo_anger"].records]
    assert len(ids) == 2000 and len(set(ids)) == 2000
    assert all([r.id for r in t.records] == ids for t in tasks.values())  # same comments
    for fid, lo, hi in [("emo_gratitude", 0.05, 0.08), ("emo_admiration", 0.08, 0.11),
                        ("emo_anger", 0.025, 0.05), ("emo_disappointment", 0.02, 0.04)]:
        assert lo < tasks[fid].selectivity < hi, fid
