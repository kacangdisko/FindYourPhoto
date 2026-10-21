"""Perceptual-hash near-duplicate detection (plan §4.2)."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm


def _phash(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return imagehash.phash(im).hash.flatten()


def phashes(paths: list[Path], workers: int | None = None) -> np.ndarray:
    """(N, 64) boolean array of 64-bit pHashes."""
    with ProcessPoolExecutor(workers) as pool:
        hashes = list(tqdm(pool.map(_phash, map(str, paths), chunksize=128),
                           total=len(paths), desc="phash"))
    return np.stack(hashes)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two sets of boolean hashes."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    matches = a @ b.T + (1 - a) @ (1 - b).T
    return (a.shape[1] - matches).astype(np.int32)


def near_duplicates(query_ids, query_hashes, ref_ids, ref_hashes,
                    threshold: int, chunk: int = 512) -> pd.DataFrame:
    """All (query, ref) pairs with Hamming distance <= threshold."""
    rows = []
    for start in range(0, len(query_hashes), chunk):
        d = hamming(query_hashes[start:start + chunk], ref_hashes)
        qi, ri = np.nonzero(d <= threshold)
        rows += [(query_ids[start + q], ref_ids[r], int(d[q, r])) for q, r in zip(qi, ri)]
    return pd.DataFrame(rows, columns=["query_id", "match_id", "distance"])
