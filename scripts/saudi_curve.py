"""How many labelled Saudi messages does it take to close the gap?

Continues training the MSA + Palestinian model on k Saudi messages per intent (mixed with an equal
number of original training rows), and tests on Saudi messages that are never used for training.
Messages too similar to the held-out ones are removed from the adaptation pool first.

A control run continues training for as long as the largest setting but with original rows only. The
MSA and Palestinian tests are not scored here: they contain the same source questions as the Saudi
messages used for training, so their accuracy would rise for the wrong reason.

Finished runs are kept in results/saudi_curve.json, so an interrupted run can continue.
"""

import dataclasses
import json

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
    recipe = dataclasses.replace(
        models.RECIPES["camelbert"], base=str(data.ROOT / "models" / "camelbert"), lr=2e-5
    )
    val = (frames["val"]["text"].tolist(), frames["val"]["label"].map(ids).tolist())
    path = data.ROOT / "results" / "saudi_curve.json"
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.exists() else []
    done = {(r["setting"], r["seed"]) for r in runs}

    for setting in [*SHOTS, "control"]:
        for seed in SEEDS if setting else [0]:
            if (str(setting), seed) in done:
                continue
            models.seed_all(seed)
            tok, model = models.build(recipe, labels)
            saudi = (
                pool.sample(frac=1, random_state=seed)
                .groupby("label")
                .head(setting if setting != "control" else max(SHOTS))
            )
            original = frames["train"].sample(
                len(saudi) * (2 if setting == "control" else 1), random_state=seed
            )
            if setting:
                mix = original if setting == "control" else pd.concat([saudi, original])
                models.fit(tok, model, recipe, (mix["text"].tolist(), mix["label"].map(ids).tolist()), val, epochs=4, seed=seed)  # fmt: skip
            guess = models.predict(tok, model, test["text"], recipe).argmax(1)
            runs.append(
                {
                    "setting": str(setting),
                    "saudi_messages": 0 if setting == "control" else len(saudi),
                    "seed": seed,
                    "saudi": score(test["label"].map(ids), guess, n_boot=200)["accuracy"],
                }
            )
            print(runs[-1], flush=True)
            summary = {
                k: {
                    "saudi_messages": round(float(g["saudi_messages"].mean())),
                    "accuracy": round(float(g["saudi"].mean()), 4),
                    "lowest": float(g["saudi"].min()),
                    "highest": float(g["saudi"].max()),
                }
                for k, g in pd.DataFrame(runs).groupby("setting")
            }
            out = {
                "held_out": len(test),
                "pool": len(pool),
                "dropped_as_too_similar": dropped,
                "runs": runs,
                "summary": summary,
            }
            path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
