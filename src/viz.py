import math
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
