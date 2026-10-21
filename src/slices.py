"""Query slices used in the data report (plan §3.3) and error analysis (plan §10)."""

import re

import pandas as pd

WORDS = {
    "color": "red orange yellow green blue purple pink brown black white gray grey "
             "gold golden silver beige tan".split(),
    "number": "two three four five six seven eight nine ten eleven twelve dozen pair couple".split(),
    "spatial": "left right behind under underneath above below beside between top front "
               "next near inside outside across".split(),
    "negation": "no not without none nobody nothing empty".split(),
    "person": "man men woman women boy boys girl girls child children kid kids baby babies "
              "person people guy guys lady ladies player players crowd toddler".split(),
}

_PATTERNS = {k: re.compile(r"\b(?:" + "|".join(v) + r")\b") for k, v in WORDS.items()}
_DIGIT = re.compile(r"\b\d+\b")


def tag(captions: pd.Series) -> pd.DataFrame:
    """Boolean slice flags plus word count and length bucket for each caption."""
    text = captions.str.lower()
    out = pd.DataFrame({k: text.str.contains(p) for k, p in _PATTERNS.items()})
    out["number"] |= text.str.contains(_DIGIT)
    out["words"] = text.str.split().str.len()
    out["length"] = pd.cut(out["words"], [0, 8, 14, 1000], labels=["short", "medium", "long"])
    return out
