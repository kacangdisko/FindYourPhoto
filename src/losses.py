"""Contrastive losses (plan §5.6). Logits are text × image, rows are texts."""

import torch
import torch.nn.functional as F


def clip_loss(logits: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE: each text picks its image and each image picks its text."""
    target = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def siglip_loss(logits: torch.Tensor) -> torch.Tensor:
    """Pairwise sigmoid loss: every pair is an independent match / non-match."""
    labels = 2 * torch.eye(len(logits), device=logits.device) - 1
    return -F.logsigmoid(labels * logits).sum() / len(logits)


def contrastive_loss(logits: torch.Tensor, siglip: bool) -> torch.Tensor:
    return siglip_loss(logits) if siglip else clip_loss(logits)


def in_batch_accuracy(logits: torch.Tensor) -> torch.Tensor:
    """Text→image top-1 accuracy within the batch."""
    return (logits.argmax(1) == torch.arange(len(logits), device=logits.device)).float().mean()
