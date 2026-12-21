"""How many labelled Saudi messages does it take to close the gap?

Continues training the MSA + Palestinian model on k Saudi messages per intent (mixed with an equal
number of original training rows), and tests on Saudi messages that are never used for training.
Messages too similar to the held-out ones are removed from the adaptation pool first.
"""

import dataclasses
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from lahja import data, models
from lahja.metrics import score

SHOTS = [0, 2, 5, 10, 20]
SEEDS = [0, 1, 2]
HELD_OUT_PER_INTENT = 18
MAX_SIMILARITY = 0.8


PER_INTENT = 40  # source questions per intent in the original BANKING77 test set


def distinct_questions(raw: pd.DataFrame) -> pd.DataFrame:
    """The file lists one version of each intent's 40 source questions, then second versions of some.

    Keeping the first 40 means no held-out message is a rewording of an adaptation message.
    """
    first = raw.groupby("label", sort=False).head(PER_INTENT)
    return first[~first["text"].map(data.key).duplicated()]


def split_saudi(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    df = df.sample(frac=1, random_state=0)
    rank = df.groupby("label").cumcount()
    test, pool = df[rank < HELD_OUT_PER_INTENT], df[rank >= HELD_OUT_PER_INTENT]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(df["text"])
    closest = (vec.transform(pool["text"]) @ vec.transform(test["text"]).T).max(axis=1).toarray().ravel()
    keep = closest < MAX_SIMILARITY
    return test, pool[keep], int((~keep).sum())


def main() -> None:
    frames, labels = data.load()
    ids = {name: i for i, name in enumerate(labels)}
    test, pool, dropped = split_saudi(distinct_questions(data.read("saudi")))
    others = {n: frames[n] for n in ("msa", "palestinian")}
    recipe = dataclasses.replace(
        models.RECIPES["camelbert"], base=str(data.ROOT / "models" / "camelbert"), lr=2e-5
    )
    val = (frames["val"]["text"].tolist(), frames["val"]["label"].map(ids).tolist())
    out = {"held_out": len(test), "pool": len(pool), "dropped_as_too_similar": dropped, "runs": []}
    for shots in SHOTS:
        for seed in SEEDS if shots else [0]:
            models.seed_all(seed)
            tok, model = models.build(recipe, labels)
            used = 0
            if shots:
                extra = pool.sample(frac=1, random_state=seed).groupby("label").head(shots)
                used = len(extra)
                mix = pd.concat([extra, frames["train"].sample(used, random_state=seed)])
                models.fit(tok, model, recipe, (mix["text"].tolist(), mix["label"].map(ids).tolist()), val, epochs=4, seed=seed)  # fmt: skip
            row = {"per_intent": shots, "saudi_messages": used, "seed": seed}
            for name, df in {"saudi": test, **others}.items():
                guess = models.predict(tok, model, df["text"], recipe).argmax(1)
                row[name] = score(df["label"].map(ids), guess, n_boot=200)["accuracy"]
            out["runs"].append(row)
            print(row, flush=True)
    table = pd.DataFrame(out["runs"]).groupby("per_intent")
    out["summary"] = [
        {"per_intent": int(k), "saudi_messages": int(g["saudi_messages"].mean())}
        | {n: round(float(np.mean(g[n])), 4) for n in ("saudi", "msa", "palestinian")}
        for k, g in table
    ]
    (data.ROOT / "results" / "saudi_curve.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
