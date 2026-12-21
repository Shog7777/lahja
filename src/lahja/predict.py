"""Label messages with the exported model. Needs onnxruntime and tokenizers, not PyTorch."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .text import normalize

ROOT = Path(__file__).resolve().parents[2]
MAX_LEN = 64


class Classifier:
    """Loads a folder written by scripts/export.py: model.onnx, tokenizer.json and config.json."""

    def __init__(self, path: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.labels: list[str] = config["labels"]
        self.threshold: float = config["threshold"]
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.enable_truncation(MAX_LEN)
        self.tok.enable_padding()
        self.session = ort.InferenceSession(path / "model.onnx", providers=["CPUExecutionProvider"])

    def probabilities(self, texts: list[str]) -> np.ndarray:
        enc = self.tok.encode_batch([normalize(t) for t in texts])
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        logits = self.session.run(["logits"], feed)[0]
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)

    def __call__(self, texts: list[str], top: int = 3) -> list[dict]:
        return [format_result(p, self.labels, self.threshold, top) for p in self.probabilities(texts)]


def format_result(probs: np.ndarray, labels: list[str], threshold: float, top: int = 3) -> dict:
    order = np.argsort(probs)[::-1][:top]
    return {
        "intent": labels[order[0]],
        "confidence": round(float(probs[order[0]]), 4),
        "needs_review": bool(probs[order[0]] < threshold),
        "top": [{"intent": labels[i], "confidence": round(float(probs[i]), 4)} for i in order],
    }


@lru_cache
def default() -> Classifier:
    return Classifier(Path(os.environ.get("LAHJA_MODEL", ROOT / "models" / "lahja-onnx")))
