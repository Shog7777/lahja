import numpy as np
import pandas as pd
import pytest
from analyze import pick_threshold
from fastapi.testclient import TestClient

from lahja import api, data, predict
from lahja.metrics import score
from lahja.text import normalize


def frame(*texts, label="a"):
    return pd.DataFrame({"label": label, "text": list(texts)})


def test_normalize():
    assert normalize("  أُريدُ   إلغـــاء البطاقةِ ") == "اريد الغاء البطاقة"


def test_clean_removes_leaks_and_repeats():
    frames = {
        "train": frame("وين بطاقتي", "كم الرسوم"),
        "saudi": frame("وين بطاقتي؟", "ابي اسكر الحساب", "ابي اسكر الحساب!"),
    }
    out, report = data.clean(frames)
    assert out["saudi"]["text"].tolist() == ["ابي اسكر الحساب"]
    assert report["saudi"] == {"rows": 3, "repeated": 1, "also_in_train": 1, "kept": 1}
    assert len(out["train"]) == 2


def test_resplit_keeps_versions_of_a_question_together():
    n = 200
    train = frame(*[f"سؤال {i} فصحى" for i in range(n)])
    val = frame(*[f"سؤال {i} عامية" for i in range(n)])
    sources = {data.key(t): t.split()[1] for t in [*train["text"], *val["text"]]}
    new_train, new_val = data.resplit(train, val, sources)
    ids = [set(f["text"].str.split().str[1]) for f in (new_train, new_val)]
    assert not ids[0] & ids[1]
    assert len(new_train) + len(new_val) == 2 * n and len(ids[1]) == 20


def test_score():
    s = score(["a", "a", "b", "b"], ["a", "a", "b", "a"])
    assert s["accuracy"] == 0.75 and s["macro_f1"] == pytest.approx(0.7333, abs=1e-3)
    assert s["accuracy_95"][0] <= 0.75 <= s["accuracy_95"][1]


def test_threshold_is_the_lowest_that_reaches_the_target():
    conf = np.array([0.2, 0.4, 0.6, 0.8])
    assert pick_threshold(conf, np.array([False, True, True, True]), target=1.0) == 0.21
    assert pick_threshold(conf, np.array([True] * 4)) == 0.0


def test_format_result_flags_low_confidence():
    r = predict.format_result(np.array([0.1, 0.5, 0.4]), ["a", "b", "c"], threshold=0.7)
    assert r["intent"] == "b" and r["needs_review"]
    assert [t["intent"] for t in r["top"]] == ["b", "c", "a"]


def test_saudi_split_never_shares_a_message():
    rows = [
        {"label": lab, "text": f"رسالة {lab} رقم {i} عن موضوع {i * 7}"} for lab in "ab" for i in range(30)
    ]
    split_saudi = pytest.importorskip("saudi_curve").split_saudi  # needs PyTorch
    test, pool, dropped = split_saudi(pd.DataFrame(rows))
    assert len(test) == 36 and len(pool) + dropped == 24
    assert not set(test["text"]) & set(pool["text"])


def test_api(monkeypatch):
    fake = lambda texts: [predict.format_result(np.array([0.9, 0.1]), ["a", "b"], 0.7) for _ in texts]  # noqa: E731
    monkeypatch.setattr(predict, "default", lambda: fake)
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/predict", json={"texts": ["وين بطاقتي", "كم الرسوم"]})
    assert [x["intent"] for x in r.json()] == ["a", "a"]
    assert client.post("/predict", json={"texts": []}).status_code == 422
    assert client.post("/predict", json={"texts": ["x" * 1001]}).status_code == 422
