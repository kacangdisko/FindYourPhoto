"""Loading an exported model and turning photos and sentences into embeddings."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import eval_transform
from src.models import DualEncoder

INFO_FILE = "findyourphoto.json"  # written by src/export.py next to the weights


def available_models(models_dir: Path) -> dict[str, Path]:
    """Exported model folders under `models_dir`, keyed by their display label."""
    found = {}
    for info in sorted(Path(models_dir).glob(f"*/{INFO_FILE}")):
        found[json.loads(info.read_text())["label"]] = info.parent
    return found


class Engine:
    def __init__(self, model_dir: Path, device: str | None = None):
        self.dir = Path(model_dir)
        self.info = json.loads((self.dir / INFO_FILE).read_text())
        self.model_id = self.info["model_id"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.encoder = DualEncoder.from_pretrained(str(self.dir))
        self.encoder.model.float()  # stored in fp16 to halve the download; fp32 is faster on CPUs
        self.encoder.to(self.device).eval()
        self.transform = eval_transform(self.encoder.mean, self.encoder.std, self.encoder.image_size)

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def encode_photos(self, images: list[Image.Image]) -> np.ndarray:
        """L2-normalised embeddings, one row per photo."""
        pixels = torch.stack([self.transform(im) for im in images])
        with self._autocast():
            return self.encoder.encode_image(pixels).cpu().numpy()

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        with self._autocast():
            return self.encoder.encode_text(self.encoder.tokenize([text]))[0].cpu().numpy()
