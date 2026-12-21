"""Text cleaning shared by training and serving. A difference between the two would cost accuracy."""

from __future__ import annotations

import re


def normalize(text: str) -> str:
    """Remove spelling variation that carries no meaning: diacritics, tatweel, alef and yaa forms."""
    text = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", str(text))
    text = re.sub("[إأآٱ]", "ا", text).replace("ى", "ي")
    return re.sub(r"\s+", " ", text).strip()


def key(text: str) -> str:
    """Two texts with the same key are the same question for leakage checks."""
    return re.sub(r"[^\w]+", " ", normalize(text)).strip()
