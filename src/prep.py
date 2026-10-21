"""Download, annotation loading, cleaning and resizing (plan §3–4)."""

import json
import re
import shutil
import tarfile
import unicodedata
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from tqdm.auto import tqdm

from . import config


# ---------- download / extract ----------

def download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def download_flickr(raw_dir: Path) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    get = partial(hf_hub_download, repo_id=config.FLICKR_HF_REPO,
                  repo_type="dataset", local_dir=raw_dir)
    return Path(get(filename=config.FLICKR_HF_ZIP)), Path(get(filename=config.FLICKR_HF_CSV))


def extract(zip_path: Path, out_dir: Path) -> Path:
    marker = out_dir / f".{zip_path.stem}.done"
    if not marker.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out_dir)
        marker.touch()
    return out_dir


def find_images(root: Path) -> dict[str, Path]:
    """Map file name -> path for every jpg under root (zip layouts vary)."""
    return {p.name: p for p in root.rglob("*.jpg")}


# ---------- annotations ----------

def load_karpathy(json_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (images, captions) from a Karpathy split file (flickr30k or coco)."""
    data = json.loads(Path(json_path).read_text())
    is_coco = data.get("dataset") == "coco"
    images, captions = [], []
    for img in data["images"]:
        image_id = f"c_{img['cocoid']}" if is_coco else f"f_{Path(img['filename']).stem}"
        images.append((image_id, img["filename"], img["split"]))
        captions += [(image_id, s["raw"]) for s in img["sentences"]]
    return (pd.DataFrame(images, columns=["image_id", "file", "split"]),
            pd.DataFrame(captions, columns=["image_id", "caption"]))


def load_flickr_csv(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fallback for Flickr30k if the Karpathy zip is unavailable (same split labels)."""
    df = pd.read_csv(csv_path)
    df["image_id"] = "f_" + df["filename"].str.removesuffix(".jpg")
    images = df[["image_id", "filename", "split"]].rename(columns={"filename": "file"})
    captions = (df.assign(caption=df["raw"].map(json.loads))
                  .explode("caption")[["image_id", "caption"]]
                  .reset_index(drop=True))
    return images, captions


def load_coco_hf() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fallback for COCO: Karpathy splits mirrored on Hugging Face (yerevann/coco-karpathy)."""
    from datasets import load_dataset

    ds = load_dataset("yerevann/coco-karpathy")
    df = pd.concat([d.to_pandas() for d in ds.values()], ignore_index=True)
    df["image_id"] = "c_" + df["cocoid"].astype(str)
    df["split"] = df["split"].replace({"validation": "val"})
    images = df[["image_id", "filename", "split"]].rename(columns={"filename": "file"})
    captions = (df.explode("sentences")[["image_id", "sentences"]]
                  .rename(columns={"sentences": "caption"})
                  .reset_index(drop=True))
    return images, captions


def clean_captions(captions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    text = (captions["caption"].astype(str)
            .map(lambda s: unicodedata.normalize("NFC", s))
            .map(lambda s: re.sub(r"\s+", " ", s).strip()))
    df = captions.assign(caption=text)
    empty = df["caption"].eq("")
    df = df[~empty]
    dup = df.assign(key=df["caption"].str.casefold()).duplicated(["image_id", "key"])
    df = df[~dup].reset_index(drop=True)
    return df, {"empty_removed": int(empty.sum()), "duplicates_removed": int(dup.sum())}


# ---------- resize ----------

def _resize_one(job: tuple[str, str, str], size: int, quality: int):
    image_id, src, dst = job
    try:
        with Image.open(src) as im:
            orig_w, orig_h = im.size
            if im.getexif().get(0x0112) in (5, 6, 7, 8):  # EXIF orientation swaps axes
                orig_w, orig_h = orig_h, orig_w
            im.draft("RGB", (size, size))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = ImageOps.fit(im, (size, size), Image.Resampling.BICUBIC)
            im.save(dst, "JPEG", quality=quality)
        return image_id, orig_w, orig_h, None
    except Exception as e:  # corrupt or unreadable file
        return image_id, None, None, f"{type(e).__name__}: {e}"


def resize_all(images: pd.DataFrame, src_lookup: dict[str, Path], out_dir: Path,
               size: int = config.IMAGE_SIZE, quality: int = config.JPEG_QUALITY,
               workers: int | None = None) -> pd.DataFrame:
    """Resize to a centred size×size crop. Adds width/height (original) and error columns."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, missing = [], []
    for image_id, file in zip(images["image_id"], images["file"]):
        src = src_lookup.get(Path(file).name)
        if src is None:
            missing.append(image_id)
        else:
            jobs.append((image_id, str(src), str(out_dir / f"{image_id}.jpg")))

    fn = partial(_resize_one, size=size, quality=quality)
    with ProcessPoolExecutor(workers) as pool:
        results = list(tqdm(pool.map(fn, jobs, chunksize=64), total=len(jobs), desc="resize"))

    res = pd.DataFrame(results, columns=["image_id", "width", "height", "error"])
    res = pd.concat([res, pd.DataFrame({"image_id": missing, "error": "missing file"})],
                    ignore_index=True)
    return images.merge(res, on="image_id", how="left")


# ---------- packaging ----------

def write_tar(files: list[Path], tar_path: Path) -> Path:
    """Uncompressed tar (JPEGs are already compressed). Built locally, then copied."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tar:
        for f in tqdm(files, desc=tar_path.name):
            tar.add(f, arcname=f.name)
    return tar_path


def copy_to(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy2(src, dst_dir / src.name))


def untar(tar_path: Path, out_dir: Path) -> Path:
    marker = out_dir / f".{tar_path.stem}.done"
    if not marker.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as tar:
            try:
                tar.extractall(out_dir, filter="data")
            except TypeError:  # Python < 3.11.4 has no filter argument
                tar.extractall(out_dir)
        marker.touch()
    return out_dir
