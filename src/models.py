"""Dual encoders: pretrained CLIP/SigLIP wrappers and the from-scratch reference (plan §5)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

MODELS = {
    "clip-b32": "openai/clip-vit-base-patch32",
    "clip-b16": "openai/clip-vit-base-patch16",
    "clip-l14": "openai/clip-vit-large-patch14",
    "siglip2-b16": "google/siglip2-base-patch16-224",
}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
LOGIT_SCALE_MAX = math.log(100)


def _features(out) -> torch.Tensor:
    # transformers >= 5 wraps projected features in an output object
    return out if torch.is_tensor(out) else out.pooler_output


class DualEncoder(nn.Module):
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

    @property
    def logit_scale(self) -> torch.nn.Parameter:
        return self.model.logit_scale

    def logits(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        """Text × image similarity logits (rows are texts)."""
        out = self.logit_scale.exp() * txt @ img.T
        return out + self.model.logit_bias if self.is_siglip else out

    def clamp_logit_scale(self) -> None:
        if not self.is_siglip:
            self.logit_scale.data.clamp_(max=LOGIT_SCALE_MAX)

    def enable_gradient_checkpointing(self) -> None:
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank update (LoRA, Hu et al. 2021).

    y = W x + (alpha / r) · B A x, with A: r × in and B: out × r. B starts at zero,
    so training starts exactly from the pretrained model.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scale

    def merged(self) -> nn.Linear:
        """A plain linear layer with the update folded in, for deployment."""
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            out.weight.copy_(self.base.weight + self.scale * self.lora_B @ self.lora_A)
            if self.base.bias is not None:
                out.bias.copy_(self.base.bias)
        return out.to(self.base.weight.device, self.base.weight.dtype)


def _replace_linears(model: nn.Module, targets: tuple[str, ...], make) -> int:
    """Swap every child module whose name is in `targets` for make(child). Returns the count."""
    swaps = [(parent, name, child) for parent in model.modules()
             for name, child in parent.named_children() if name in targets]
    for parent, name, child in swaps:
        setattr(parent, name, make(child))
    return len(swaps)


def add_lora(model: nn.Module, rank: int, alpha: float, dropout: float,
             targets: tuple[str, ...] = ("q_proj", "v_proj")) -> None:
    n = _replace_linears(model, targets, lambda m: LoRALinear(m, rank, alpha, dropout))
    if n == 0:
        raise ValueError(f"No layers named {targets} found")


def merge_lora(model: nn.Module) -> None:
    """Fold every LoRA update into its base layer (no extra cost at inference)."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, name, child.merged())


def apply_strategy(enc: DualEncoder, strategy: str, blocks: int = 2, lora_rank: int = 16) -> None:
    """Set which parameters train (plan §6, E1). 'full' leaves everything trainable."""
    if strategy == "full":
        return
    for p in enc.model.parameters():
        p.requires_grad = False

    keep = ["visual_projection", "text_projection", "logit_scale", "logit_bias"]
    if enc.is_siglip:
        keep += ["vision_model.head", "text_model.head"]  # SigLIP's projection equivalents

    if strategy == "lora":
        add_lora(enc.model, lora_rank, alpha=2 * lora_rank, dropout=0.05)  # new A, B are trainable
        keep = ["logit_scale", "logit_bias"]
    elif strategy == "partial":
        for tower in ("vision_model", "text_model"):
            n = len(getattr(enc.model, tower).encoder.layers)
            keep += [f"{tower}.encoder.layers.{i}." for i in range(n - blocks, n)]
        keep += ["vision_model.post_layernorm", "text_model.final_layer_norm"]
    elif strategy != "projection":
        raise ValueError(f"Unknown strategy: {strategy}")

    for name, p in enc.model.named_parameters():
        if any(k in name for k in keep):
            p.requires_grad = True


class ScratchDualEncoder(nn.Module):
    """R1: ResNet-18 + 4-layer text Transformer, randomly initialised (plan §5.5)."""

    is_siglip = False

    def __init__(self, tokenizer, dim: int = 256, width: int = 256, layers: int = 4,
                 heads: int = 4, max_length: int = 64):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mean, self.std = list(CLIP_MEAN), list(CLIP_STD)
        self.image_size = 224

        resnet = torchvision.models.resnet18(weights=None)
        resnet.fc = nn.Identity()
        self.image_encoder = resnet
        self.image_proj = nn.Linear(512, dim, bias=False)

        self.token_embedding = nn.Embedding(len(tokenizer), width)
        self.position_embedding = nn.Parameter(torch.randn(max_length, width) * 0.01)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.text_encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln_final = nn.LayerNorm(width)
        self.text_proj = nn.Linear(width, dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    @property
    def device(self) -> torch.device:
        return self.logit_scale.device

    def tokenize(self, texts: list[str]) -> dict:
        tok = self.tokenizer(texts, padding=True, max_length=self.max_length,
                             truncation=True, return_tensors="pt")
        return {"input_ids": tok["input_ids"], "attention_mask": tok["attention_mask"]}

    def encode_text(self, tokens: dict) -> torch.Tensor:
        ids = tokens["input_ids"].to(self.device)
        mask = tokens["attention_mask"].to(self.device).bool()
        length = ids.shape[1]
        x = self.token_embedding(ids) + self.position_embedding[:length]
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=self.device), 1)
        x = self.ln_final(self.text_encoder(x, mask=causal, src_key_padding_mask=~mask))
        eot = x[torch.arange(len(x), device=self.device), mask.sum(1) - 1]  # end-of-text token
        return F.normalize(self.text_proj(eot).float(), dim=-1)

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.image_proj(self.image_encoder(pixels.to(self.device))).float(), dim=-1)

    def logits(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        return self.logit_scale.exp() * txt @ img.T

    def clamp_logit_scale(self) -> None:
        self.logit_scale.data.clamp_(max=LOGIT_SCALE_MAX)

    def enable_gradient_checkpointing(self) -> None:
        raise RuntimeError("Not supported for the from-scratch model; lower the batch size instead.")


def build(model: str, strategy: str = "full", blocks: int = 2, lora_rank: int = 16) -> nn.Module:
    if model == "scratch":
        return ScratchDualEncoder(AutoTokenizer.from_pretrained(MODELS["clip-b32"]))
    enc = DualEncoder.from_pretrained(model)
    apply_strategy(enc, strategy, blocks, lora_rank)
    return enc
