"""Pick the review threshold on validation data, measure it per dialect, and list common confusions."""

import argparse
import json

import numpy as np
import pandas as pd

from lahja import data

TARGET = 0.97  # wanted accuracy on the validation messages that are answered automatically


def pick_threshold(confidence: np.ndarray, correct: np.ndarray, target: float = TARGET) -> float:
    """Lowest threshold whose accepted messages reach the target accuracy."""
    for t in np.arange(0.0, 1.0, 0.01):
        accepted = confidence >= t
        if accepted.any() and correct[accepted].mean() >= target:
            return round(float(t), 2)
    return 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="camelbert")
    args = ap.parse_args()
    results = data.ROOT / "results"
    df = pd.read_csv(results / f"{args.name}_predictions.csv")
    df["correct"] = df["label"] == df["predicted"]
    val = df[df["split"] == "val"]
    t = pick_threshold(val["confidence"].to_numpy(), val["correct"].to_numpy())
    out = {"model": args.name, "threshold": t, "target_on_validation": TARGET, "splits": {}, "confusions": {}}
    for name, g in df.groupby("split"):
        auto = g[g["confidence"] >= t]
        out["splits"][name] = {
            "answered_automatically": round(len(auto) / len(g), 4),
            "accuracy_when_automatic": round(float(auto["correct"].mean()), 4),
            "accuracy_overall": round(float(g["correct"].mean()), 4),
        }
        if name in data.UNSEEN:
            pairs = (
                g[~g["correct"]].groupby(["label", "predicted"]).size().sort_values(ascending=False).head(5)
            )
            out["confusions"][name] = [
                {"true": a, "predicted": b, "count": int(n)} for (a, b), n in pairs.items()
            ]
    (results / f"review_threshold_{args.name}.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
