from dataclasses import dataclass
from pathlib import Path

SEED = 42

# Stored image size. Models random/centre-crop this to 224 at load time.
IMAGE_SIZE = 256
JPEG_QUALITY = 95

KARPATHY_URL = "https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip"
COCO_VAL2014_URL = "http://images.cocodataset.org/zips/val2014.zip"
FLICKR_HF_REPO = "nlphuji/flickr30k"
FLICKR_HF_ZIP = "flickr30k-images.zip"
FLICKR_HF_CSV = "flickr_annotations_30k.csv"

# ArchiveSim (plan §4.3)
ARCHIVE_SIZES = (1_000, 5_000, 10_000, 20_000, 30_000)
STUDY_GALLERY_SIZE = 10_000
BURST_TARGETS = 200
BURST_VARIANTS = 3

# pHash near-duplicate threshold (Hamming distance on 64-bit hashes)
PHASH_THRESHOLD = 6


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def meta(self) -> Path:
        return self.data / "meta"

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def images(self) -> Path:
        return self.data / "images"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def results(self) -> Path:
        return self.root / "results"

    def make_dirs(self) -> "Paths":
        for p in (self.data, self.meta, self.checkpoints, self.results):
            p.mkdir(parents=True, exist_ok=True)
        return self


DRIVE = Paths(Path("/content/drive/MyDrive/FindYourPhoto"))
LOCAL = Paths(Path("/content/work"))
