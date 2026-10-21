"""Single results table (plan §16.1): one row per run × eval × setting × metric."""

from pathlib import Path

import pandas as pd

KEY = ["run", "eval"]


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"setting": str}) if path.exists() else pd.DataFrame()


def log(rows: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Append rows, replacing earlier rows of the same run and eval."""
    old = load(path)
    if not old.empty:
        stale = old.set_index(KEY).index.isin(rows.set_index(KEY).index)
        rows = pd.concat([old[~stale], rows], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)
    return rows


def save_ranks(ranks: dict[str, pd.DataFrame], run: str, results_dir: Path) -> None:
    """Per-query ranks, for error analysis and paired bootstrap (plan §7.4, §10)."""
    out = results_dir / "ranks" / run
    out.mkdir(parents=True, exist_ok=True)
    for name, df in ranks.items():
        df.to_csv(out / f"{name}.csv", index=False)


def table(df: pd.DataFrame, eval_: str, metric: str = "R@10") -> pd.DataFrame:
    """Runs × settings for one eval and metric."""
    sub = df[(df["eval"] == eval_) & (df["metric"] == metric)]
    return sub.pivot(index="run", columns="setting", values="value")
