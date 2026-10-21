"""Deterministic image corruptions for the robustness test sets (plan §4.4).

Seen types are also used (randomly) as E4 training augmentation; unseen types never are.
"""

import io
import zlib

import numpy as np
from PIL import Image, ImageFilter, ImageOps

SEEN = ("blur", "jpeg", "fade", "grayscale")
UNSEEN = ("noise", "lowres", "rotate", "scan")

LEVELS = {
    "blur": (1.0, 2.0, 3.5),           # Gaussian radius (px)
    "jpeg": (30, 15, 7),               # JPEG quality
    "fade": (0.3, 0.6, 0.9),           # sepia/fade strength
    "grayscale": (0.5, 0.75, 1.0),     # desaturation amount
    "noise": (8, 16, 32),              # Gaussian sigma (0-255 scale)
    "lowres": (0.5, 0.25, 0.125),      # downscale factor
    "rotate": (90, 180, 270),          # degrees (lost EXIF orientation)
    "scan": (0.3, 0.5, 0.7),           # vignette strength + border
}

_SEPIA = np.array([[0.393, 0.769, 0.189],
                   [0.349, 0.686, 0.168],
                   [0.272, 0.534, 0.131]], dtype=np.float32)


def _to_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def blur(im, radius, rng=None):
    return im.filter(ImageFilter.GaussianBlur(radius))


def jpeg(im, quality, rng=None):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def fade(im, s, rng=None):
    arr = np.asarray(im, dtype=np.float32)
    sepia = arr @ _SEPIA.T
    mixed = (1 - s) * arr + s * sepia
    return _to_img(mixed * (1 - 0.3 * s) + 40 * s)  # lower contrast, lifted blacks


def grayscale(im, s, rng=None):
    return Image.blend(im, ImageOps.grayscale(im).convert("RGB"), s)


def noise(im, sigma, rng):
    arr = np.asarray(im, dtype=np.float32)
    return _to_img(arr + rng.normal(0, sigma, arr.shape))


def lowres(im, factor, rng=None):
    w, h = im.size
    small = im.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BICUBIC)


def rotate(im, degrees, rng=None):
    ops = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
           270: Image.Transpose.ROTATE_270}
    return im.transpose(ops[degrees])


def scan(im, s, rng=None):
    """Vignetting plus an off-white scanner/print border."""
    w, h = im.size
    y, x = np.mgrid[0:h, 0:w]
    r2 = ((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
    mask = 1 - s * np.clip(r2 / 2, 0, 1)
    vignetted = _to_img(np.asarray(im, dtype=np.float32) * mask[..., None])

    b = max(1, int(0.08 * s * min(w, h)))
    canvas = Image.new("RGB", (w, h), (236, 231, 218))
    canvas.paste(vignetted.resize((w - 2 * b, h - 2 * b), Image.Resampling.BICUBIC), (b, b))
    return canvas


_FUNCS = {f.__name__: f for f in (blur, jpeg, fade, grayscale, noise, lowres, rotate, scan)}


def corrupt(im: Image.Image, name: str, severity: int, key: str = "") -> Image.Image:
    """Apply corruption `name` at severity 1-3. `key` (e.g. image_id) seeds any randomness."""
    level = LEVELS[name][severity - 1]
    rng = np.random.default_rng(zlib.crc32(f"{key}|{name}|{severity}".encode()))
    return _FUNCS[name](im.convert("RGB"), level, rng)
