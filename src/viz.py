import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def show_grid(images, titles=None, cols: int = 6, size: float = 2.2):
    """Plot PIL images or image paths in a grid."""
    titles = titles or [""] * len(images)
    rows = max(1, math.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, im, title in zip(axes.flat, images, titles):
        if isinstance(im, (str, Path)):
            im = Image.open(im)
        ax.imshow(im)
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    return fig


def show_retrievals(examples: list[dict], size: float = 2.0):
    """One row per query: the target image, then the top retrieved images (the target in green if found).

    Each example: {"title", "target", "target_id", "retrieved": [(image_id, path, score), ...]}.
    """
    cols = 1 + max(len(e["retrieved"]) for e in examples)
    fig, axes = plt.subplots(len(examples), cols, figsize=(cols * size, len(examples) * (size + 0.5)), squeeze=False)
    for row, e in zip(axes, examples):
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis("off")
        row[0].axis("on")
        row[0].imshow(Image.open(e["target"]))
        row[0].set_title("target", fontsize=8)
        row[0].set_ylabel(textwrap.fill(e["title"], 28), fontsize=8, rotation=0, ha="right", va="center")
        for ax, (image_id, path, score) in zip(row[1:], e["retrieved"]):
            ax.imshow(Image.open(path))
            ax.set_title(f"{score:.3f}", fontsize=8)
            if image_id == e["target_id"]:
                ax.axis("on")
                for spine in ax.spines.values():
                    spine.set(color="limegreen", linewidth=4)
    fig.tight_layout()
    return fig


def plot_history(histories: dict, title: str = ""):
    """Training curves for one or more runs: loss, in-batch accuracy, val recall, temperature."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.6))
    for (label, h), color in zip(histories.items(), plt.rcParams["axes.prop_cycle"].by_key()["color"] * 10):
        axes[0].plot(h["epoch"], h["train_loss"], color=color, label=f"{label} train")
        axes[0].plot(h["epoch"], h["val_loss"], color=color, linestyle="--", label=f"{label} val")
        axes[1].plot(h["epoch"], h["train_acc"], color=color, label=label)
        axes[2].plot(h["epoch"], h["val_R@sum"], color=color, marker="o", markersize=3, label=label)
        axes[3].plot(h["epoch"], h["logit_scale"], color=color, label=label)
    titles = ["Loss (solid train, dashed val)", "Train in-batch accuracy (%)", "Val R@1+R@5+R@10", "Logit scale (1/τ)"]
    for ax, t in zip(axes, titles):
        ax.set(title=t, xlabel="epoch")
    axes[2].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
