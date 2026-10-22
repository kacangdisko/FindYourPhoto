"""Training loop shared by every run: R1 from scratch, baseline B and experiments E1–E6 (plan §5–6, §8)."""

import gc
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config, corruptions, results
from .data import image_path
from .evaluate import (EvalSuite, compute_rows, device_name, encode_images, encode_texts, metrics,
                       target_ranks)
from .losses import contrastive_loss, in_batch_accuracy
from .models import build

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # tokenizer runs in the main process only
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation

RESUME_EVERY_MIN = 15  # resume checkpoints are large; save at most this often


@dataclass
class Config:
    run: str
    model: str = "clip-b32"            # key in models.MODELS, or "scratch"
    strategy: str = "full"             # full | partial | lora | projection
    partial_blocks: int = 2
    lora_rank: int = 16
    lr: float = 1e-5
    batch_size: int = 256
    epochs: int = 10
    patience: int | None = None        # None: full schedule, best epoch still chosen on val
    warmup: float = 0.05
    weight_decay: float = 0.1
    augment: str = "crop"              # crop | archive
    grad_checkpointing: str = "auto"   # auto (only after an out-of-memory error) | on | off
    seeds: list = field(default_factory=lambda: [0, 1, 2])

    @classmethod
    def load(cls, path) -> "Config":
        return cls(**yaml.safe_load(Path(path).read_text()))


# ---------- data ----------

class ArchiveAugment:
    """E4: mild colour jitter (no hue shift, captions mention colours) + seen-type corruptions."""

    def __init__(self):
        self.jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)

    def __call__(self, im: Image.Image) -> Image.Image:
        im = self.jitter(im)
        if random.random() < 0.2:
            im = corruptions.blur(im, random.uniform(0.5, 2.5))
        if random.random() < 0.3:
            im = corruptions.jpeg(im, random.randint(30, 90))
        if random.random() < 0.15:
            im = corruptions.fade(im, random.uniform(0.2, 0.7))
        if random.random() < 0.1:
            im = corruptions.grayscale(im, 1.0)
        return im


def train_transform(mean, std, size: int, augment: str) -> T.Compose:
    # No horizontal flip: captions say "left" and "right"
    ops = [ArchiveAugment()] if augment == "archive" else []
    ops += [T.RandomResizedCrop(size, scale=(0.8, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(ops)


class TrainPairs(Dataset):
    """Each image once per epoch, paired with one of its captions drawn at random."""

    def __init__(self, image_ids, captions: pd.DataFrame, root: Path, transform, seed: int):
        grouped = captions.groupby("image_id")["caption"].apply(list)
        self.ids = list(image_ids)
        self.captions = [grouped[i] for i in self.ids]
        self.paths = [image_path(root, i) for i in self.ids]
        self.transform = transform
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        # Workers are re-created every epoch, so they see the new choice
        rng = np.random.default_rng([self.seed, epoch])
        self.choice = [int(rng.integers(len(c))) for c in self.captions]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        return self.transform(im), self.captions[i][self.choice[i]]


# ---------- helpers ----------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """No decay on biases, norms, embeddings and the temperature (plan §5.7)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        skip = p.ndim < 2 or any(k in name for k in ("token_embedding", "position_embedding", "logit_"))
        (no_decay if skip else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def warmup_cosine(total_steps: int, warmup: float):
    warm = max(1, int(total_steps * warmup))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_steps - warm))))
    return factor


def weights(model: torch.nn.Module, strategy: str) -> dict:
    """What gets checkpointed: everything (incl. BN buffers) for full runs, else trainable params."""
    if strategy == "full":
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}


def load_weights(model: torch.nn.Module, state: dict) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]}")


@torch.no_grad()
def validate(model, suite: EvalSuite, batch_size: int) -> dict:
    """Val loss with fixed batching (first caption per image, fixed order) and full-gallery val recall."""
    ids, q, targets = suite.flickr["val"]
    img = encode_images(model, suite.paths(ids), ids)
    txt = encode_texts(model, q["caption"].tolist())
    out = metrics(target_ranks(txt, img, targets))

    first = pd.Series(np.arange(len(q))).groupby(targets).first().to_numpy()
    txt_first = txt[torch.tensor(first, device=txt.device)]
    total = 0.0
    for s in range(0, len(img), batch_size):
        logits = model.logits(img[s:s + batch_size], txt_first[s:s + batch_size])
        total += contrastive_loss(logits, model.is_siglip).item() * len(logits)
    out["loss"] = total / len(img)
    out["R@sum"] = out["R@1"] + out["R@5"] + out["R@10"]
    return out


# ---------- training ----------

def train_seed(cfg: Config, seed: int, suite: EvalSuite, meta: dict, image_root: Path,
               drive: config.Paths, pilot: bool = False):
    """Train one seed. Returns (model with best weights, history, summary)."""
    run_id = f"{cfg.run}-s{seed}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16

    seed_everything(seed)
    model = build(cfg.model, cfg.strategy, cfg.partial_blocks, cfg.lora_rank).to(device)
    grad_ckpt = cfg.grad_checkpointing == "on"
    if grad_ckpt:
        model.enable_gradient_checkpointing()

    flickr = meta["flickr"]
    pairs = TrainPairs(flickr.loc[flickr["split"] == "train", "image_id"], meta["flickr_captions"],
                       image_root, train_transform(model.mean, model.std, model.image_size, cfg.augment), seed)
    loader = DataLoader(pairs, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                        num_workers=os.cpu_count(), pin_memory=use_amp,
                        generator=torch.Generator().manual_seed(seed))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.98), eps=1e-6)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(cfg.epochs * len(loader), cfg.warmup))
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    ckpt_dir = drive.checkpoints / cfg.run
    hist_dir = _mkdir(drive.results / "history")
    gpu = device_name(device)
    (hist_dir / f"{run_id}.json").write_text(json.dumps(asdict(cfg) | {"seed": seed, "gpu": gpu}, indent=2))
    resume_path = drive.checkpoints / "resume" / f"{run_id}.pt"
    history, start, best, best_state, bad = [], 0, -1.0, None, 0
    if resume_path.exists() and not pilot:
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st["grad_ckpt"] and not grad_ckpt:
            model.enable_gradient_checkpointing()
            grad_ckpt = True
        load_weights(model, st["weights"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        history, start, best, best_state, bad = st["history"], st["epoch"] + 1, st["best"], st["best_state"], st["bad"]
        print(f"Resumed {run_id} after epoch {start}")
    last_resume_save = time.time()

    def step(images, captions):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            img = model.encode_image(images)
            txt = model.encode_text(model.tokenize(captions))
        logits = model.logits(img, txt)
        loss = contrastive_loss(logits, model.is_siglip)
        scaler.scale(loss).backward()
        return loss, logits

    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    t_run = time.time()
    for epoch in range(start, cfg.epochs):
        model.train()
        pairs.set_epoch(epoch)
        t0, n, sums = time.time(), 0, {"loss": 0.0, "acc": 0.0, "grad_norm": 0.0}
        for images, captions in loader:
            out_of_memory = False
            try:
                loss, logits = step(images, captions)
            except torch.cuda.OutOfMemoryError:
                if cfg.grad_checkpointing != "auto" or grad_ckpt:
                    raise
                out_of_memory = True
            if out_of_memory:
                # Retry outside the except block: the traceback keeps the failed step's activations alive
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                model.enable_gradient_checkpointing()
                grad_ckpt = True
                print("Out of memory: gradient checkpointing enabled")
                loss, logits = step(images, captions)

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            model.clamp_logit_scale()

            n += 1
            sums["loss"] += loss.item()
            sums["acc"] += in_batch_accuracy(logits.detach()).item() * 100
            sums["grad_norm"] += grad_norm.item()
        train_time = time.time() - t0

        val = validate(model, suite, cfg.batch_size)
        row = {"epoch": epoch + 1, "lr": scheduler.get_last_lr()[0],
               "train_loss": sums["loss"] / n, "train_acc": sums["acc"] / n, "grad_norm": sums["grad_norm"] / n,
               "val_loss": val["loss"], "val_R@1": val["R@1"], "val_R@5": val["R@5"],
               "val_R@10": val["R@10"], "val_R@sum": val["R@sum"],
               "logit_scale": model.logit_scale.exp().item(),
               "epoch_sec": train_time, "pairs_per_s": n * cfg.batch_size / train_time}
        history.append(row)
        print(f"{run_id} epoch {row['epoch']:>2}  loss {row['train_loss']:.3f}/{row['val_loss']:.3f}  "
              f"val R@1 {row['val_R@1']:.1f}  R@sum {row['val_R@sum']:.1f}  {train_time:.0f}s")

        if pilot:
            return model, pd.DataFrame(history), {"sec_per_epoch": train_time, "grad_ckpt": grad_ckpt}

        if row["val_R@sum"] > best:
            best, best_state, bad = row["val_R@sum"], weights(model, cfg.strategy), 0
        else:
            bad += 1
        pd.DataFrame(history).to_csv(hist_dir / f"{run_id}.csv", index=False)

        if cfg.patience is not None and bad >= cfg.patience:
            print(f"Early stop: no val improvement for {cfg.patience} epochs")
            break
        if epoch + 1 < cfg.epochs and time.time() - last_resume_save > RESUME_EVERY_MIN * 60:
            _atomic_save({"epoch": epoch, "weights": weights(model, cfg.strategy), "best_state": best_state,
                          "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                          "scaler": scaler.state_dict(), "history": history, "best": best, "bad": bad,
                          "grad_ckpt": grad_ckpt}, resume_path)
            last_resume_save = time.time()

    load_weights(model, best_state)
    hist = pd.DataFrame(history)
    summary = {
        "epochs_run": len(hist), "best_epoch": int(hist.loc[hist["val_R@sum"].idxmax(), "epoch"]),
        "best_val_R@sum": best, "train_minutes": hist["epoch_sec"].sum() / 60,
        "sec_per_epoch": hist["epoch_sec"].mean(), "wall_minutes_this_session": (time.time() - t_run) / 60,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0,
        "grad_checkpointing": float(grad_ckpt),
        "gpu": gpu,
    }
    _keep_best_checkpoint(cfg, seed, best, best_state, ckpt_dir)
    resume_path.unlink(missing_ok=True)
    return model, hist, summary


def run_config(cfg: Config, suite: EvalSuite, meta: dict, image_root: Path, drive: config.Paths,
               seeds=None, pilot: bool = False, cu_per_hour: float = 5.0) -> None:
    """Train and fully evaluate every seed of a config; finished seeds are skipped."""
    runs_csv = drive.results / "runs.csv"
    _check_gpu_free()
    print(f"{cfg.run} on {device_name(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))}")
    for seed in seeds if seeds is not None else cfg.seeds:
        run_id = f"{cfg.run}-s{seed}"
        done = results.evals_done(results.load(runs_csv), run_id)
        missing = suite.missing(done)
        if not pilot and not missing:
            print(f"{run_id}: already done, skipping")
            continue
        if not pilot and done & set(suite.evals):
            # only the best seed's weights are kept, so a partly evaluated seed is trained again
            print(f"{run_id}: missing {', '.join(missing)}; training again")

        model, hist, summary = train_seed(cfg, seed, suite, meta, image_root, drive, pilot=pilot)
        if pilot:
            minutes = summary["sec_per_epoch"] * cfg.epochs / 60
            print(f"\nPilot {cfg.run}: {summary['sec_per_epoch']:.0f} s/epoch → ~{minutes:.0f} min per "
                  f"{cfg.epochs}-epoch seed → ~{minutes / 60 * cu_per_hour * len(cfg.seeds):.1f} CU "
                  f"for {len(cfg.seeds)} seeds at {cu_per_hour} CU/h (training only, excl. evaluation)")
            return

        rows, ranks = suite.run_all(model, run_id, verbose=False)
        gpu = summary.pop("gpu")  # stored as the setting of the train rows
        train_rows = pd.DataFrame([(run_id, "train", gpu, k, float(v)) for k, v in summary.items()],
                                  columns=rows.columns)
        results.log(pd.concat([rows, train_rows, compute_rows(model, run_id)]), runs_csv)
        results.save_ranks(ranks, run_id, drive.results)
        test = metrics(ranks["flickr_test"]["rank"])
        print(f"{run_id} done: test R@1 {test['R@1']:.1f}  R@10 {test['R@10']:.1f}\n")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _check_gpu_free(limit_gb: float = 1.0) -> None:
    """Stop early if an earlier crash still holds GPU memory in this session."""
    if not torch.cuda.is_available():
        return
    gc.collect()
    torch.cuda.empty_cache()
    used = torch.cuda.memory_allocated() / 1e9
    if used > limit_gb:
        raise RuntimeError(f"{used:.1f} GB of GPU memory is still held by an earlier run. "
                           "Use Runtime → Restart session, then run all cells again.")


def _keep_best_checkpoint(cfg: Config, seed: int, score: float, state: dict, ckpt_dir: Path) -> None:
    """One checkpoint per config (plan §14): the seed with the best val R@sum, stored in fp16."""
    meta_path = ckpt_dir / "best.json"
    if meta_path.exists() and json.loads(meta_path.read_text())["val_R@sum"] >= score:
        return
    half = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    _atomic_save(half, ckpt_dir / "best.pt")
    meta_path.write_text(json.dumps({"seed": seed, "val_R@sum": score, "config": asdict(cfg)}, indent=2))


def _atomic_save(obj, path: Path) -> None:
    _mkdir(path.parent)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
