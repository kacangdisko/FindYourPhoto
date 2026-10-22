"""Turning a trained checkpoint into a self-contained model folder for the offline app (plan §11.0)."""

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoImageProcessor

from .models import MODELS, DualEncoder, build, merge_lora
from .train import Config, load_weights

INFO_FILE = "findyourphoto.json"


def load_best(cfg: Config, ckpt_dir: Path) -> tuple[DualEncoder, dict]:
    """The best seed's weights for a config (see train._keep_best_checkpoint), in fp32."""
    if cfg.model == "scratch":
        raise ValueError("The from-scratch reference model is not exported")
    meta = json.loads((ckpt_dir / "best.json").read_text())
    state = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    enc = build(cfg.model, cfg.strategy, cfg.partial_blocks, cfg.lora_rank)
    load_weights(enc, {k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    if cfg.strategy == "lora":
        merge_lora(enc.model)  # no adapter overhead at inference
    return enc, meta


def export_model(enc: DualEncoder, cfg: Config, meta: dict, out_dir: Path, label: str) -> str:
    """Write weights (fp16), tokenizer, image processor and an info file. Returns the model id."""
    out_dir.mkdir(parents=True, exist_ok=True)
    enc.model.half().save_pretrained(out_dir)
    enc.model.float()
    enc.tokenizer.save_pretrained(out_dir)
    AutoImageProcessor.from_pretrained(MODELS[cfg.model]).save_pretrained(out_dir)

    digest = hashlib.sha256()
    for f in sorted(out_dir.glob("*.safetensors")):
        digest.update(f.read_bytes())
    model_id = f"{cfg.run}-s{meta['seed']}-{digest.hexdigest()[:8]}"
    info = {"model_id": model_id, "label": label, "run": cfg.run, "seed": meta["seed"],
            "backbone": MODELS[cfg.model], "val_R@sum": meta["val_R@sum"]}
    (out_dir / INFO_FILE).write_text(json.dumps(info, indent=2))
    return model_id
