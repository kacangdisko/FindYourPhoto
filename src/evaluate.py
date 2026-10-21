"""Text-to-image retrieval evaluation (plan §7)."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config, corruptions
from .archive import select_gallery
from .data import ImageDataset, eval_transform, image_path

KS = (1, 5, 10)


def _autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


@torch.no_grad()
def encode_images(model, paths, keys=None, corruption=None, batch_size: int = 256,
                  workers: int | None = None) -> torch.Tensor:
    model.eval()
    ds = ImageDataset(paths, eval_transform(model.mean, model.std, model.image_size), keys, corruption)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=os.cpu_count() if workers is None else workers,
                        pin_memory=model.device.type == "cuda")
    with _autocast(model.device):
        return torch.cat([model.encode_image(x) for x in loader])


@torch.no_grad()
def encode_texts(model, texts: list[str], batch_size: int = 1024) -> torch.Tensor:
    model.eval()
    with _autocast(model.device):
        return torch.cat([model.encode_text(model.tokenize(texts[i:i + batch_size]))
                          for i in range(0, len(texts), batch_size)])


@torch.no_grad()
def target_ranks(text_emb, image_emb, targets, chunk: int = 1024) -> np.ndarray:
    """1-based rank of each query's target image (targets: gallery index per query)."""
    targets = torch.tensor(np.asarray(targets), device=image_emb.device)
    out = []
    for s in range(0, len(text_emb), chunk):
        sims = text_emb[s:s + chunk] @ image_emb.T
        target = sims.gather(1, targets[s:s + chunk, None])
        out.append((sims > target).sum(1) + 1)
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def multi_target_ranks(text_emb, image_emb, positive: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """1-based rank of the best-scoring positive, ignoring other positives (positive: bool Q×N)."""
    positive = torch.tensor(positive, device=image_emb.device)
    out = []
    for s in range(0, len(text_emb), chunk):
        sims = text_emb[s:s + chunk] @ image_emb.T
        pos = positive[s:s + chunk]
        best = sims.masked_fill(~pos, float("-inf")).max(1, keepdim=True).values
        out.append(((sims > best) & ~pos).sum(1) + 1)
    return torch.cat(out).cpu().numpy()


def metrics(ranks) -> dict:
    r = np.asarray(ranks)
    out = {f"R@{k}": float((r <= k).mean() * 100) for k in KS}
    out.update(MRR=float((1 / r).mean()), MedR=float(np.median(r)), n=len(r))
    return out


@torch.no_grad()
def image_throughput(model, batch_size: int = 256, iters: int = 10) -> float:
    """Model-only image encoding speed (images/s), excluding data loading."""
    model.eval()
    x = torch.randn(batch_size, 3, model.image_size, model.image_size, device=model.device)
    sync = torch.cuda.synchronize if model.device.type == "cuda" else (lambda: None)
    with _autocast(model.device):
        for _ in range(2):
            model.encode_image(x)
        sync()
        start = time.perf_counter()
        for _ in range(iters):
            model.encode_image(x)
        sync()
    return batch_size * iters / (time.perf_counter() - start)


def compute_rows(model, run: str) -> pd.DataFrame:
    """Size and GPU speed figures for the comparison table (plan §7.3)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    values = {"params_total": total, "params_trainable": trainable,
              "embed_dim": encode_texts(model, ["a photo"]).shape[-1],
              "images_per_s": image_throughput(model)}
    return pd.DataFrame([(run, "compute", str(model.device.type), k, float(v)) for k, v in values.items()],
                        columns=["run", "eval", "setting", "metric", "value"])


class EvalSuite:
    """All evaluations from plan §7.2 except the user-study queries."""

    def __init__(self, meta: dict, image_root: Path, sizes=config.ARCHIVE_SIZES):
        self.root = image_root
        self.sizes = sizes
        f, fc = meta["flickr"], meta["flickr_captions"]
        self.flickr = {s: self._queries(f.loc[f["split"] == s, "image_id"], fc) for s in ("val", "test")}
        c = meta["coco"]
        self.coco = self._queries(c.loc[c["split"] == "test", "image_id"], meta["coco_captions"])
        self.archive = meta["archivesim"]

    @staticmethod
    def _queries(image_ids, captions):
        ids = sorted(image_ids)
        index = {i: k for k, i in enumerate(ids)}
        q = captions[captions["image_id"].isin(index)].reset_index(drop=True)
        return ids, q, q["image_id"].map(index).to_numpy()

    def paths(self, ids):
        return [image_path(self.root, i) for i in ids]

    def split_ranks(self, model, split: str = "val") -> np.ndarray:
        """Flickr30k val/test ranks; used for early stopping during training."""
        ids, q, targets = self.flickr[split]
        txt = encode_texts(model, q["caption"].tolist())
        return target_ranks(txt, encode_images(model, self.paths(ids), ids), targets)

    def run_all(self, model, run: str, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
        """Returns (metric rows, per-query rank tables)."""
        rows, ranks = [], {}

        def add(eval_, setting, r):
            rows.extend((run, eval_, setting, k, v) for k, v in metrics(r).items())
            if verbose:
                print(f"{eval_:<12} {setting:<16} R@10 {metrics(r)['R@10']:.1f}")

        # clean Flickr30k test
        ids, q, targets = self.flickr["test"]
        txt = encode_texts(model, q["caption"].tolist())
        r = target_ranks(txt, encode_images(model, self.paths(ids), ids), targets)
        add("flickr_test", "clean", r)
        ranks["flickr_test"] = q.assign(rank=r)

        # robustness: same queries, every gallery image corrupted
        for name in corruptions.SEEN + corruptions.UNSEEN:
            for sev in (1, 2, 3):
                img = encode_images(model, self.paths(ids), ids, corruption=(name, sev))
                add("robustness", f"{name}/{sev}", target_ranks(txt, img, targets))

        # scalability and bursts on ArchiveSim (encode the largest gallery once)
        gal = select_gallery(self.archive, max(self.sizes), bursts=True).reset_index(drop=True)
        gal_ids = gal["image_id"].tolist()
        gal_emb = encode_images(model, self.paths(gal_ids), gal_ids)

        burst_parents = set(gal.loc[gal["role"] == "burst", "parent_id"])
        bq = q["image_id"].isin(burst_parents).to_numpy()
        btxt, bq_ids = txt[torch.as_tensor(np.flatnonzero(bq), device=txt.device)], q.loc[bq, "image_id"].to_numpy()

        for size in self.sizes:
            in_size = (gal["min_gallery"] <= size).to_numpy()
            plain = in_size & (gal["role"] != "burst").to_numpy()

            cols = np.flatnonzero(plain)
            pos = {gal_ids[c]: k for k, c in enumerate(cols)}
            r = target_ranks(txt, gal_emb[cols], [pos[i] for i in q["image_id"]])
            add("archivesim", str(size), r)
            if size == max(self.sizes):
                ranks["archivesim"] = q.assign(rank=r)

            add("bursts", f"{size}/none", target_ranks(btxt, gal_emb[cols], [pos[i] for i in bq_ids]))
            cols_b = np.flatnonzero(in_size)
            pos_b = {gal_ids[c]: k for k, c in enumerate(cols_b)}
            add("bursts", f"{size}/strict",
                target_ranks(btxt, gal_emb[cols_b], [pos_b[i] for i in bq_ids]))
            parents = gal["parent_id"].to_numpy()[cols_b]
            add("bursts", f"{size}/tolerant",
                multi_target_ranks(btxt, gal_emb[cols_b], bq_ids[:, None] == parents[None, :]))

        # forgetting: COCO 5k test, never trained on
        ids, q, targets = self.coco
        txt = encode_texts(model, q["caption"].tolist())
        r = target_ranks(txt, encode_images(model, self.paths(ids), ids), targets)
        add("coco_test", "clean", r)
        ranks["coco_test"] = q.assign(rank=r)

        return pd.DataFrame(rows, columns=["run", "eval", "setting", "metric", "value"]), ranks
