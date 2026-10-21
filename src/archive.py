"""ArchiveSim: simulated personal archive for evaluation and the user study (plan §4.3)."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from tqdm.auto import tqdm

from . import config


def build_archivesim(target_ids, distractor_ids, sizes=config.ARCHIVE_SIZES,
                     seed: int = config.SEED) -> pd.DataFrame:
    """Nested galleries: a gallery of size G = all targets + the first G - n_targets distractors.

    `min_gallery` is the smallest gallery size an image belongs to.
    """
    targets = sorted(target_ids)
    n_t = len(targets)
    if sizes[0] < n_t:
        raise ValueError(f"Smallest gallery ({sizes[0]}) is smaller than the target set ({n_t}).")

    rng = np.random.default_rng(seed)
    n_d = min(sizes[-1] - n_t, len(distractor_ids))
    if n_d < sizes[-1] - n_t:
        print(f"Warning: only {n_d} distractors available; largest gallery will be {n_t + n_d}.")
    order = rng.permutation(sorted(distractor_ids))[:n_d]

    levels = np.array(sizes)
    min_gallery = levels[np.searchsorted(levels - n_t, np.arange(n_d), side="right")]

    rows = [(t, "target", t, sizes[0]) for t in targets]
    rows += [(d, "distractor", d, int(g)) for d, g in zip(order, min_gallery)]
    return pd.DataFrame(rows, columns=["image_id", "role", "parent_id", "min_gallery"])


def select_gallery(manifest: pd.DataFrame, size: int, bursts: bool = False) -> pd.DataFrame:
    keep = manifest["min_gallery"] <= size
    if not bursts:
        keep &= manifest["role"] != "burst"
    return manifest[keep]


# ---------- bursts ----------

def burst_variant(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Simulated burst shot: small tilt, slight reframing, brightness change.

    The crop stays inside the rotated image, so no black corners appear.
    """
    w, h = im.size
    angle = rng.uniform(-3, 3)
    rad = math.radians(abs(angle))
    safe = 1 / (math.cos(rad) + math.sin(rad))  # largest centred crop free of corners
    scale = min(rng.uniform(0.90, 0.95), safe)

    out = im.rotate(angle, resample=Image.Resampling.BICUBIC)
    cw, ch = int(w * scale), int(h * scale)
    slack_x, slack_y = int((safe - scale) * w / 2), int((safe - scale) * h / 2)
    x0 = (w - cw) // 2 + int(rng.integers(-slack_x, slack_x + 1))
    y0 = (h - ch) // 2 + int(rng.integers(-slack_y, slack_y + 1))
    out = out.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.BICUBIC)
    return ImageEnhance.Brightness(out).enhance(rng.uniform(0.9, 1.1))


def make_bursts(manifest: pd.DataFrame, image_dir: Path, out_dir: Path,
                n_targets: int = config.BURST_TARGETS, variants: int = config.BURST_VARIANTS,
                seed: int = config.SEED) -> pd.DataFrame:
    """Create burst variants for a random subset of targets; return manifest with them appended."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1)
    targets = manifest.loc[manifest["role"] == "target", "image_id"].to_numpy()
    chosen = rng.choice(sorted(targets), size=n_targets, replace=False)

    rows = []
    for t in tqdm(sorted(chosen), desc="bursts"):
        with Image.open(image_dir / f"{t}.jpg") as im:
            im = im.convert("RGB")
            for k in range(variants):
                vid = f"{t}_b{k}"
                burst_variant(im, rng).save(out_dir / f"{vid}.jpg", "JPEG", quality=config.JPEG_QUALITY)
                rows.append((vid, "burst", t, manifest["min_gallery"].min()))

    bursts = pd.DataFrame(rows, columns=manifest.columns)
    return pd.concat([manifest, bursts], ignore_index=True)


# ---------- user-study gallery ----------

def build_study_gallery(manifest: pd.DataFrame, originals: dict[str, Path], out_dir: Path,
                        size: int = config.STUDY_GALLERY_SIZE, seed: int = config.SEED) -> pd.DataFrame:
    """Copy the size-N gallery from original images, renamed IMG_xxxxx.jpg with EXIF stripped.

    `originals` maps image_id -> original file. Returns the name mapping (keep it private).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = select_gallery(manifest, size)["image_id"].to_numpy()
    ids = np.random.default_rng(seed + 2).permutation(sorted(ids))

    rows = []
    for i, image_id in enumerate(tqdm(ids, desc="study gallery"), start=1):
        name = f"IMG_{i:05d}.jpg"
        with Image.open(originals[image_id]) as im:
            ImageOps.exif_transpose(im).convert("RGB").save(out_dir / name, "JPEG", quality=90)
        rows.append((name, image_id))
    return pd.DataFrame(rows, columns=["file", "image_id"])
