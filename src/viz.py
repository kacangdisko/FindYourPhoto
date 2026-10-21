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
