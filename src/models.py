"""Dual-encoder wrapper over Hugging Face CLIP and SigLIP checkpoints (plan §5)."""

import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

MODELS = {
    "clip-b32": "openai/clip-vit-base-patch32",
    "clip-b16": "openai/clip-vit-base-patch16",
    "siglip2-b16": "google/siglip2-base-patch16-224",
}


def _features(out) -> torch.Tensor:
    # transformers >= 5 wraps projected features in an output object
    return out if torch.is_tensor(out) else out.pooler_output


class DualEncoder(torch.nn.Module):
    def __init__(self, model, tokenizer, mean, std, image_size: int = 224):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.mean, self.std = list(mean), list(std)
        self.image_size = image_size
        self.is_siglip = model.config.model_type.startswith("siglip")
        self.max_length = 64 if self.is_siglip else 77

    @classmethod
    def from_pretrained(cls, name_or_path: str) -> "DualEncoder":
        path = MODELS.get(name_or_path, name_or_path)
        proc = AutoImageProcessor.from_pretrained(path)
        model = AutoModel.from_pretrained(path)
        return cls(model, AutoTokenizer.from_pretrained(path), proc.image_mean, proc.image_std,
                   model.config.vision_config.image_size)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def tokenize(self, texts: list[str]) -> dict:
        if self.is_siglip:
            # SigLIP was trained on lowercased text, padded to 64 tokens, without an attention mask
            tok = self.tokenizer([t.lower() for t in texts], padding="max_length",
                                 max_length=self.max_length, truncation=True, return_tensors="pt")
            return {"input_ids": tok["input_ids"]}
        tok = self.tokenizer(texts, padding=True, max_length=self.max_length,
                             truncation=True, return_tensors="pt")
        return {"input_ids": tok["input_ids"], "attention_mask": tok["attention_mask"]}

    def encode_text(self, tokens: dict) -> torch.Tensor:
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        return F.normalize(_features(self.model.get_text_features(**tokens)).float(), dim=-1)

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        out = self.model.get_image_features(pixel_values=pixels.to(self.device))
        return F.normalize(_features(out).float(), dim=-1)

