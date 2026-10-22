"""Text-to-image retrieval evaluation (plan §7)."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import config, corruptions
from .archive import select_gallery
from .data import ArrayDataset, ImageDataset, eval_transform, image_path

KS = (1, 5, 10)
EVALS = ("flickr_test", "robustness", "archivesim", "bursts", "coco_test", "cifar100")
FLICKR_TEST_EVALS = {"flickr_test", "robustness", "archivesim", "bursts"}

# Prompt ensemble for zero-shot classification, a subset of CLIP's CIFAR templates
CIFAR_TEMPLATES = ("a photo of a {}.", "a blurry photo of a {}.", "a low resolution photo of a {}.",
                   "a photo of the small {}.", "a photo of the big {}.")


def _autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


@torch.no_grad()
def encode_dataset(model, ds, batch_size: int = 256, workers: int | None = None) -> torch.Tensor:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, num_workers=os.cpu_count() if workers is None else workers,
                        pin_memory=model.device.type == "cuda")
    with _autocast(model.device):
        return torch.cat([model.encode_image(x) for x in loader])


def encode_images(model, paths, keys=None, corruption=None, **kwargs) -> torch.Tensor:
    transform = eval_transform(model.mean, model.std, model.image_size)
    return encode_dataset(model, ImageDataset(paths, transform, keys, corruption), **kwargs)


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


@torch.no_grad()
def zero_shot_accuracy(model, cifar: dict) -> dict:
    """Zero-shot classification: each image gets the class whose averaged prompt embedding is closest."""
    img = encode_dataset(model, ArrayDataset(cifar["images"], eval_transform(model.mean, model.std, model.image_size)))
    prompts = [t.format(c) for c in cifar["classes"] for t in CIFAR_TEMPLATES]
    txt = encode_texts(model, prompts).view(len(cifar["classes"]), len(CIFAR_TEMPLATES), -1)
    class_emb = F.normalize(txt.mean(1), dim=-1)
    top5 = (img @ class_emb.T).topk(5, dim=1).indices.cpu()
    labels = torch.tensor(cifar["labels"])
    return {"acc@1": float((top5[:, 0] == labels).float().mean() * 100),
            "acc@5": float((top5 == labels[:, None]).any(1).float().mean() * 100),
            "n": len(labels)}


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


def device_name(device: torch.device) -> str:
    """GPU model (e.g. 'NVIDIA L4'), so speed and memory figures say what hardware they came from."""
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


def compute_rows(model, run: str) -> pd.DataFrame:
    """Size and GPU speed figures for the comparison table (plan §7.3)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    values = {"params_total": total, "params_trainable": trainable,
              "embed_dim": encode_texts(model, ["a photo"]).shape[-1],
              "images_per_s": image_throughput(model)}
    return pd.DataFrame([(run, "compute", device_name(model.device), k, float(v)) for k, v in values.items()],
                        columns=["run", "eval", "setting", "metric", "value"])


class EvalSuite:
    """All evaluations from plan §7.2 except the user-study queries."""

    def __init__(self, meta: dict, image_root: Path, cifar: dict | None = None, sizes=config.ARCHIVE_SIZES):
        self.root = image_root
        self.sizes = sizes
        self.cifar = cifar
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

    @property
    def evals(self) -> tuple[str, ...]:
        return EVALS if self.cifar is not None else tuple(e for e in EVALS if e != "cifar100")

    def missing(self, done) -> list[str]:
        """Evaluations of this suite not yet in `done`."""
        return [e for e in self.evals if e not in done]

    def run_all(self, model, run: str, skip=(), verbose: bool = True) -> tuple[pd.DataFrame, dict]:
        """Run every evaluation not in `skip`. Returns (metric rows, per-query rank tables)."""
        todo = set(self.missing(skip))
        rows, ranks = [], {}

        def add(eval_, setting, values: dict):
            rows.extend((run, eval_, setting, k, v) for k, v in values.items())
            if verbose:
                main = "acc@1" if "acc@1" in values else "R@10"
                print(f"{eval_:<12} {setting:<16} {main} {values[main]:.1f}")

        if todo & FLICKR_TEST_EVALS:
            ids, q, targets = self.flickr["test"]
            txt = encode_texts(model, q["caption"].tolist())

        if "flickr_test" in todo:
            r = target_ranks(txt, encode_images(model, self.paths(ids), ids), targets)
            add("flickr_test", "clean", metrics(r))
            ranks["flickr_test"] = q.assign(rank=r)

        if "robustness" in todo:  # same queries, every gallery image corrupted
            for name in corruptions.SEEN + corruptions.UNSEEN:
                for sev in (1, 2, 3):
                    img = encode_images(model, self.paths(ids), ids, corruption=(name, sev))
                    add("robustness", f"{name}/{sev}", metrics(target_ranks(txt, img, targets)))

        if todo & {"archivesim", "bursts"}:
            self._archive(model, q, txt, todo, add, ranks)

        if "coco_test" in todo:  # similar-domain transfer (also Flickr photos)
            ids, q, targets = self.coco
            r = target_ranks(encode_texts(model, q["caption"].tolist()),
                             encode_images(model, self.paths(ids), ids), targets)
            add("coco_test", "clean", metrics(r))
            ranks["coco_test"] = q.assign(rank=r)

        if "cifar100" in todo:  # out-of-domain forgetting probe
            add("cifar100", "zeroshot", zero_shot_accuracy(model, self.cifar))

        return pd.DataFrame(rows, columns=["run", "eval", "setting", "metric", "value"]), ranks

    def _archive(self, model, q, txt, todo, add, ranks) -> None:
        """Scalability and bursts on ArchiveSim, encoding the largest gallery once."""
        gal = select_gallery(self.archive, max(self.sizes), bursts=True).reset_index(drop=True)
        gal_ids = gal["image_id"].tolist()
        gal_emb = encode_images(model, self.paths(gal_ids), gal_ids)

        burst_parents = set(gal.loc[gal["role"] == "burst", "parent_id"])
        bq = q["image_id"].isin(burst_parents).to_numpy()
        btxt = txt[torch.as_tensor(np.flatnonzero(bq), device=txt.device)]
        bq_ids = q.loc[bq, "image_id"].to_numpy()

        for size in self.sizes:
            in_size = (gal["min_gallery"] <= size).to_numpy()
            cols = np.flatnonzero(in_size & (gal["role"] != "burst").to_numpy())
            pos = {gal_ids[c]: k for k, c in enumerate(cols)}

            if "archivesim" in todo:
                r = target_ranks(txt, gal_emb[cols], [pos[i] for i in q["image_id"]])
                add("archivesim", str(size), metrics(r))
                if size == max(self.sizes):
                    ranks["archivesim"] = q.assign(rank=r)

            if "bursts" in todo:
                cols_b = np.flatnonzero(in_size)
                pos_b = {gal_ids[c]: k for k, c in enumerate(cols_b)}
                parents = gal["parent_id"].to_numpy()[cols_b]
                add("bursts", f"{size}/none", metrics(target_ranks(btxt, gal_emb[cols], [pos[i] for i in bq_ids])))
                add("bursts", f"{size}/strict",
                    metrics(target_ranks(btxt, gal_emb[cols_b], [pos_b[i] for i in bq_ids])))
                add("bursts", f"{size}/tolerant",
                    metrics(multi_target_ranks(btxt, gal_emb[cols_b], bq_ids[:, None] == parents[None, :])))
