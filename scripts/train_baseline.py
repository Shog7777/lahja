"""TF-IDF (words and characters) with a linear SVM: the bar any neural model has to beat."""

import json
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from lahja import data
from lahja.metrics import score


def pipeline():
    return make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
        ),
        LinearSVC(C=0.5),
    )


def main() -> None:
    frames, _ = data.load()
    t = time.time()
    model = pipeline().fit(frames["train"]["text"], frames["train"]["label"])
    out = {"model": "tfidf-svm", "minutes": round((time.time() - t) / 60, 2), "tests": {}}
    for name in ["val", *data.TESTS]:
        out["tests"][name] = score(frames[name]["label"], model.predict(frames[name]["text"]))
        print(name, out["tests"][name], flush=True)
    (data.ROOT / "results" / "tfidf-svm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
