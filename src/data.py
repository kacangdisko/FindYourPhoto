"""Staging prepared data from Drive and serving images to models."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from . import config, corruptions, prep

FOLDERS = {"flickr30k_256": "flickr30k", "coco_256": "coco", "bursts_256": "bursts"}
_BURST = re.compile(r"_b\d+$")


def stage_images(drive: config.Paths, local: config.Paths) -> Path:
    """Unpack the image tars from Drive onto local disk (skipped if already done)."""
    for tar, folder in FOLDERS.items():
        prep.untar(drive.data / f"{tar}.tar", local.images / folder)
    return local.images


def image_path(root: Path, image_id: str) -> Path:
    if _BURST.search(image_id):
        folder = "bursts"
    else:
        folder = "flickr30k" if image_id.startswith("f_") else "coco"
    return root / folder / f"{image_id}.jpg"


def load_meta(meta: Path) -> dict[str, pd.DataFrame]:
    flickr = pd.read_csv(meta / "flickr30k_images.csv")
    coco = pd.read_csv(meta / "coco_images.csv")
    return {
        "flickr": flickr[flickr["drop_reason"].isna()].reset_index(drop=True),
        "flickr_captions": pd.read_csv(meta / "flickr30k_captions.csv"),
        "coco": coco[coco["drop_reason"].isna()].reset_index(drop=True),
        "coco_captions": pd.read_csv(meta / "coco_captions.csv"),
        "archivesim": pd.read_csv(meta / "archivesim.csv"),
    }


def load_cifar100(root: Path) -> dict:
    """CIFAR-100 test set: the out-of-domain forgetting probe (plan §7.2). Downloaded once to `root`."""
    try:
        from torchvision.datasets import CIFAR100

        ds = CIFAR100(root, train=False, download=True)
        images, labels, classes = ds.data, np.asarray(ds.targets), ds.classes
    except Exception as e:  # original host unreachable: same test set mirrored on Hugging Face
        print(f"torchvision download failed ({e}); using the Hugging Face copy")
        from datasets import load_dataset

        ds = load_dataset("uoft-cs/cifar100", split="test", cache_dir=str(root / "hf"))
        images = np.stack([np.asarray(im.convert("RGB")) for im in ds["img"]])
        labels = np.asarray(ds["fine_label"])
        classes = ds.features["fine_label"].names
    return {"images": images, "labels": labels, "classes": [c.replace("_", " ") for c in classes]}


def eval_transform(mean, std, size: int = 224) -> T.Compose:
    """Resize the stored 256 px square to the model's input size, as in its own preprocessing."""
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class ImageDataset(Dataset):
    def __init__(self, paths, transform, keys=None, corruption: tuple[str, int] | None = None):
        self.paths = list(paths)
        self.keys = list(keys) if keys is not None else [str(p) for p in self.paths]
        self.transform = transform
        self.corruption = corruption

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        if self.corruption:
            name, severity = self.corruption
            im = corruptions.corrupt(im, name, severity, key=self.keys[i])
        return self.transform(im)


class ArrayDataset(Dataset):
    """Images held in memory as an (N, H, W, 3) uint8 array."""

    def __init__(self, images: np.ndarray, transform):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i]))
