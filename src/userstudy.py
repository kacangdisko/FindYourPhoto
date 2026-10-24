"""User-study logs (plan §12) as tables: one row per trial, per query and per questionnaire."""

import json
from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

SUS_ITEMS = [f"sus{i}" for i in range(1, 11)]
LIKERT_ITEMS = ["useful", "trust", "would_use"]


def read_logs(folder: Path) -> list[dict]:
    """Every event from every participant's .jsonl file."""
    events = []
    for f in sorted(Path(folder).glob("*.jsonl")):
        events += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    if not events:
        raise FileNotFoundError(f"no study logs in {folder}")
    return events


def tables(events: list[dict]) -> dict[str, pd.DataFrame]:
    """trials: one row per finished, scored trial; queries: one row per search or find-similar in those
    trials; surveys: one row per questionnaire. Practice and interrupted trials are left out."""
    ev = pd.DataFrame(events)
    scored = ev[(ev["event"] == "trial_end") & ~ev["practice"].astype(bool)]
    trials = scored[["participant", "trial", "condition", "target", "found", "reason", "seconds",
                     "queries", "pages"]].reset_index(drop=True)
    trials = trials.astype({"trial": int, "found": bool, "seconds": float, "queries": int, "pages": int})
    keep = trials.set_index(["participant", "trial"]).index

    q = ev[ev["event"].isin(["query", "similar"])].copy()
    q = q[q.set_index(["participant", "trial"]).index.isin(keep)]
    q = q.drop(columns="target").merge(trials[["participant", "trial", "target"]], on=["participant", "trial"])
    q["kind"] = q["event"]
    q["first"] = (q["event"] == "query") & (q["n"] == 1)
    queries = q[["participant", "trial", "target", "kind", "n", "text", "rank", "first", "seconds"]]
    queries = queries.astype({"trial": int, "rank": int, "seconds": float})

    first = queries[queries["first"]].set_index(["participant", "trial"])["rank"]
    trials["first_rank"] = trials.set_index(["participant", "trial"]).index.map(first)

    surveys = ev[ev["event"] == "survey"].drop(columns=["event", "time"]).reset_index(drop=True)
    if len(surveys):
        surveys[SUS_ITEMS + LIKERT_ITEMS] = surveys[SUS_ITEMS + LIKERT_ITEMS].astype(int)
        surveys["SUS"] = surveys.apply(sus_score, axis=1)
    return {"trials": trials, "queries": queries.reset_index(drop=True), "surveys": surveys}


def sus_score(row) -> float:
    """System Usability Scale, 0–100: odd items score (answer − 1), even items (5 − answer), times 2.5."""
    odd = sum(row[f"sus{i}"] - 1 for i in range(1, 11, 2))
    even = sum(5 - row[f"sus{i}"] for i in range(2, 11, 2))
    return (odd + even) * 2.5


class AppImages(Dataset):
    """Photos prepared exactly as the app prepares them (EXIF orientation, 256 px centre square),
    followed by the model's own transform."""

    def __init__(self, paths, transform):
        from app.photos import load_photo  # the app's preprocessing is the reference

        self.paths, self.transform, self.load = list(paths), transform, load_photo

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(self.load(self.paths[i]))
