"""Single results table (plan §16.1): one row per run × eval × setting × metric."""

from pathlib import Path

import pandas as pd

COLUMNS = ["run", "eval", "setting", "metric", "value"]
KEY = ["run", "eval"]


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"setting": str}, keep_default_na=False, na_values={"value": [""]})


def evals_done(df: pd.DataFrame, run: str) -> set[str]:
    return set(df.loc[df["run"] == run, "eval"])


def forget(path: Path, runs: list[str]) -> int:
    """Remove every row of the given runs so they are trained and evaluated again."""
    df = load(path)
    keep = ~df["run"].isin(runs)
    df[keep].to_csv(path, index=False)
    return int((~keep).sum())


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


SUMMARY = {  # label: (eval, setting or None for any, metric)
    "R@1": ("flickr_test", "clean", "R@1"),
    "R@5": ("flickr_test", "clean", "R@5"),
    "R@10": ("flickr_test", "clean", "R@10"),
    "MRR": ("flickr_test", "clean", "MRR"),
    "R@10 @30k": ("archivesim", "30000", "R@10"),
    "COCO R@10": ("coco_test", "clean", "R@10"),
    "CIFAR-100 acc": ("cifar100", "zeroshot", "acc@1"),
    "best epoch": ("train", None, "best_epoch"),
    "train min": ("train", None, "train_minutes"),
    "trainable M": ("compute", None, "params_trainable"),
}


def summary(df: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    """Mean ± std over seeds for each config (run ids are '<config>-s<seed>' or a plain name)."""
    configs = list(dict.fromkeys(configs))  # drop repeats, keep order
    df = df.assign(config=df["run"].str.replace(r"-s\d+$", "", regex=True))
    df = df[df["config"].isin(configs)]
    cols = {}
    for label, (eval_, setting, metric) in SUMMARY.items():
        sub = df[(df["eval"] == eval_) & (df["metric"] == metric)]
        if setting is not None:
            sub = sub[sub["setting"] == setting]
        g = sub.groupby("config")["value"]
        scale = 1e-6 if label == "trainable M" else 1
        digits = 3 if label == "MRR" else 1
        cols[label] = pd.Series({c: f"{m * scale:.{digits}f}" + (f" ± {s * scale:.{digits}f}" if n > 1 else "")
                                 for c, m, s, n in zip(g.mean().index, g.mean(), g.std().fillna(0), g.count())})
    table = pd.DataFrame(cols)
    table.insert(0, "seeds", df[df["eval"] == "flickr_test"].groupby("config")["run"].nunique())
    gpus = df[df["eval"] == "train"].groupby("config")["setting"].agg(lambda s: ", ".join(sorted(set(s) - {""})))
    table.insert(1, "gpu", gpus.reindex(table.index).fillna(""))
    return table.reindex([c for c in configs if c in table.index])
