"""Error analysis (plan §10) and paired bootstrap (plan §7.4) on saved per-query ranks."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import slices

# Failure categories for the manual audit (plan §10). Keys go in the `category` column.
CATEGORIES = {
    "counting": "Counting",
    "attribute": "Attribute binding",
    "spatial": "Spatial relation",
    "negation": "Negation",
    "small_detail": "Small / background detail",
    "fine_grained": "Fine-grained",
    "ambiguous": "Ambiguous caption (false failure)",
    "near_duplicate": "Near-duplicate / similar scene",
    "caption_error": "Caption error",
    "other": "Other",
}
ARTEFACTS = {"ambiguous", "caption_error"}  # benchmark problems, not model errors


def load_ranks(results_dir: Path, runs: list[str], eval_: str) -> pd.DataFrame:
    """Queries (image_id, caption) with one rank column per run, checking every run saw the same queries."""
    out = None
    for run in runs:
        f = results_dir / "ranks" / run / f"{eval_}.csv"
        if not f.exists():
            print(f"missing: {f.relative_to(results_dir)}")
            continue
        df = pd.read_csv(f)
        if out is None:
            out = df[["image_id", "caption"]].copy()
        elif not (len(df) == len(out) and (df["image_id"].values == out["image_id"].values).all()
                  and (df["caption"].values == out["caption"].values).all()):
            raise ValueError(f"{run}/{eval_} has different queries from the other runs")
        out[run] = df["rank"].to_numpy()
    if out is None:
        raise FileNotFoundError(f"no {eval_} ranks for {runs}")
    return out


def seed_runs(columns, config_name: str) -> list[str]:
    """Run ids of one configuration: '<config>-s<seed>', or the plain name for single runs like R0."""
    pattern = re.compile(rf"{re.escape(config_name)}(-s\d+)?")
    return [c for c in columns if pattern.fullmatch(c)]


def hits(ranks: pd.DataFrame, config_name: str, k: int) -> np.ndarray:
    """Per-query recall@k in %, averaged over the configuration's seeds."""
    runs = seed_runs(ranks.columns, config_name)
    if not runs:
        raise KeyError(f"no ranks for {config_name}")
    return (ranks[runs].to_numpy() <= k).mean(1) * 100


def slice_masks(queries: pd.DataFrame) -> dict[str, np.ndarray]:
    """Query groups from plan §10. 'Person in image' holds if any caption of the image mentions a person."""
    tags = slices.tag(queries["caption"])
    person = tags["person"].groupby(queries["image_id"]).transform("any").to_numpy()
    masks = {"all": np.ones(len(queries), bool)}
    for k in ("number", "color", "spatial", "negation"):
        masks[f"{k} word"] = tags[k].to_numpy()
    for b in ("short", "medium", "long"):
        masks[f"{b} caption"] = (tags["length"] == b).to_numpy()
    masks["person in image"] = person
    masks["no person in image"] = ~person
    return {k: m for k, m in masks.items() if m.any()}


def bootstrap_weights(groups, n: int = 1000, seed: int = 0) -> np.ndarray:
    """Cluster-bootstrap weights (n × queries). Images are drawn with replacement and keep all their
    captions, because the five captions of one image are not independent queries."""
    codes, unique = pd.factorize(np.asarray(groups))
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                       for _ in range(n)])
    return counts[:, codes].astype(np.float32)


def _mean(x, w, mask=None):
    w = w if mask is None else w * mask
    return (w * x).sum(1) / w.sum(1)


def difference(a, b, weights, mask=None) -> dict:
    """Mean of a − b (percentage points) over the masked queries, with a 95% bootstrap CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    m = np.ones(len(d), bool) if mask is None else np.asarray(mask)
    lo, hi = np.percentile(_mean(d, weights, m), [2.5, 97.5])
    return {"n": int(m.sum()), "diff": d[m].mean(), "ci_low": lo, "ci_high": hi}


def interaction(a, b, mask, weights) -> dict:
    """(a − b) on queries in `mask` minus (a − b) on the others: does the change differ for that group?"""
    d = np.asarray(a, float) - np.asarray(b, float)
    m = np.asarray(mask)
    samples = _mean(d, weights, m) - _mean(d, weights, ~m)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"in group": d[m].mean(), "rest": d[~m].mean(), "difference": d[m].mean() - d[~m].mean(),
            "ci_low": lo, "ci_high": hi}


def audit_sample(ranks: np.ndarray, n_fail: int = 100, n_success: int = 30, k: int = 10,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Query indices for the manual audit: up to `n_fail` failures (rank > k) and `n_success` successes."""
    rng = np.random.default_rng(seed)
    fail, ok = np.flatnonzero(ranks > k), np.flatnonzero(ranks <= k)
    pick = lambda idx, n: np.sort(rng.choice(idx, min(n, len(idx)), replace=False))
    return pick(fail, n_fail), pick(ok, n_success)


def categories(tagged: pd.DataFrame) -> pd.Series:
    """Category key of each tagged row (keys or full labels accepted, untagged rows dropped)."""
    lookup = {**{k: k for k in CATEGORIES}, **{v.lower(): k for k, v in CATEGORIES.items()}}
    cats = tagged["category"].fillna("").astype(str).str.strip().str.lower()
    unknown = sorted(set(cats) - set(lookup) - {""})
    if unknown:
        raise ValueError(f"unknown categories {unknown}; use one of {list(CATEGORIES)}")
    return cats[cats != ""].map(lookup)


def audit_summary(tagged: pd.DataFrame, failure_rate: float, n_failures: int) -> tuple[pd.DataFrame, dict]:
    """Category frequencies and R@10 with benchmark artefacts removed (plan §10 step 3).

    `failure_rate` is the share of all test queries that failed (in %). The audited failures are a random
    sample of all `n_failures`, so the artefact share found in the sample is applied to all failures; the
    range covers only sampling (finite-population corrected, so it shrinks to nothing when every failure
    was tagged), not disagreement about the tags themselves.
    """
    cats = categories(tagged)
    counts = cats.value_counts().reindex(list(CATEGORIES), fill_value=0)
    table = pd.DataFrame({"category": [CATEGORIES[c] for c in counts.index], "count": counts.values,
                          "%": (counts.values / max(len(cats), 1) * 100).round(1)}, index=counts.index)
    artefact = float(cats.isin(ARTEFACTS).mean()) if len(cats) else 0.0
    n = max(len(cats), 1)
    se = np.sqrt(artefact * (1 - artefact) / n * max(n_failures - n, 0) / max(n_failures - 1, 1))
    real = lambda share: 100 - failure_rate * (1 - share)
    return table[table["count"] > 0], {
        "tagged": len(cats), "artefact share %": artefact * 100,
        "R@10 as measured": 100 - failure_rate,
        "R@10 without artefacts": real(artefact),
        "sampling range": (real(max(artefact - 1.96 * se, 0)), real(min(artefact + 1.96 * se, 1))),
    }
