"""Load ArBanking77 with splits that do not leak.

Two problems in the released files are handled here:
- a few test messages also appear word for word in the training data;
- almost every validation message is a paraphrase or translation of a training message (they share a
  source question), so accuracy on the released validation file says little about new questions.
  Training and validation are pooled and split again by source question.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .text import key, normalize

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SOURCE = "https://raw.githubusercontent.com/SinaLab/ArBanking77/main/data/"
FILES = {
    "train": "Banking77_Arabized_MSA_PAL_train.csv",
    "val": "Banking77_Arabized_MSA_PAL_val.csv",
    "msa": "Banking77_Arabized_MSA_test.csv",
    "palestinian": "Banking77_Arabized_PAL_test.csv",
    "saudi": "Banking77_Arabized_Saudi_test.csv",
    "moroccan": "Banking77_Arabized_Moroccan_test.csv",
    "tunisian": "Banking77_Arabized_Tunisian_test.csv",
}
CORPUS = "Banking77_full_corpus.csv"  # links every message to its English source question
VAL_SHARE = 0.1
TESTS = ["msa", "palestinian", "saudi", "moroccan", "tunisian"]
UNSEEN = ["saudi", "moroccan", "tunisian"]  # dialects with no example in the training data


def read(name: str, raw: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(raw / FILES[name]).dropna()
    df["label"] = df["label"].str.strip()
    df["text"] = df["text"].map(normalize)
    return df


def clean(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Drop repeats inside each split, and val/test rows whose text is already in the training data."""
    train_keys = set(frames["train"]["text"].map(key))
    out, report = {}, {}
    for name, df in frames.items():
        keys = df["text"].map(key)
        repeated = keys.duplicated() | (keys == "")
        leaked = keys.isin(train_keys) & ~repeated if name != "train" else repeated & False
        out[name] = df[~repeated & ~leaked].reset_index(drop=True)
        report[name] = {
            "rows": len(df),
            "repeated": int(repeated.sum()),
            "also_in_train": int(leaked.sum()),
            "kept": len(out[name]),
        }
    return out, report


def source_ids(raw: Path = RAW) -> dict[str, str]:
    """Message key -> ID of the English question it was written from."""
    corpus = pd.read_csv(raw / CORPUS, dtype=str, on_bad_lines="skip")
    out: dict[str, str] = {}
    for col in ("Question_MSA1", "Question_MSA2", "Question_PAL1", "Question_PAL2"):
        for text, qid in zip(corpus[col], corpus["QID"], strict=True):
            if isinstance(text, str):
                out.setdefault(key(text), qid)
    return out


def resplit(
    train: pd.DataFrame, val: pd.DataFrame, sources: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool both files and split again so that no source question is on both sides."""
    pool = pd.concat([train, val], ignore_index=True)
    source = pool["text"].map(key).map(lambda k: sources.get(k, k))
    unique = pd.Series(sorted(source.unique()))
    held_out = set(unique.sample(frac=VAL_SHARE, random_state=0))
    in_val = source.isin(held_out)
    return pool[~in_val].reset_index(drop=True), pool[in_val].reset_index(drop=True)


def load() -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Clean splits and the sorted list of the 77 intents."""
    frames = {name: read(name) for name in FILES}
    frames["train"], frames["val"] = resplit(frames["train"], frames["val"], source_ids())
    frames, _ = clean(frames)
    return frames, sorted(frames["train"]["label"].unique())
