"""Finding photos in a folder and loading them the way the models saw them in training (plan §4.1, §11.2)."""

from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
try:  # iPhone photos, if the optional pillow-heif package is installed
    from pillow_heif import register_heif_opener

    register_heif_opener()
    EXTENSIONS |= {".heic", ".heif"}
except ImportError:
    pass

INDEX_DIR = ".findyourphoto"  # index files live in this hidden folder inside the photo folder
STORED_SIZE = 256             # training images were stored as 256 px centre squares (plan §4.1)


def find_photos(folder: Path) -> list[Path]:
    """Every photo under `folder`, skipping hidden files and folders (including the index)."""
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in EXTENSIONS and p.is_file()
                  and not any(part.startswith(".") for part in p.relative_to(folder).parts))


def _open(path: Path, size: int) -> Image.Image:
    with Image.open(path) as im:
        im.draft("RGB", (size, size))  # decode large JPEGs at reduced size; much faster
        return ImageOps.exif_transpose(im).convert("RGB")  # convert() loads the pixels before closing


def load_photo(path: Path) -> Image.Image:
    """Centre square at the training resolution, with EXIF orientation applied."""
    return ImageOps.fit(_open(path, STORED_SIZE), (STORED_SIZE, STORED_SIZE), Image.Resampling.BICUBIC)


def thumbnail(path: Path, size: int = 320) -> Image.Image:
    """Whole photo, shrunk for display."""
    im = _open(path, size)
    im.thumbnail((size, size))
    return im
