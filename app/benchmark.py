"""CPU speed of each exported model on this computer (plan §11.3).

Measures indexing speed including photo decoding, model-only image speed, query latency and memory.
Run from the repository root:
    python -m app.benchmark --models path/to/models --photos path/to/some/photos
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import torch

from .engine import Engine, available_models
from .photos import find_photos, load_photo

QUERIES = ["a dog running on the beach", "two children sitting on a red bench",
           "a man in a blue shirt riding a bicycle", "people dancing at a wedding",
           "an old woman cooking in a kitchen"]


def _rss_gb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / 1e9


def benchmark(engine: Engine, photos: list[Path], batch_size: int = 32) -> dict:
    engine.encode_photos([load_photo(photos[0])])  # warm-up
    start = time.perf_counter()
    images = []
    for i in range(0, len(photos), batch_size):
        batch = [load_photo(p) for p in photos[i:i + batch_size]]
        engine.encode_photos(batch)
        images += batch
    with_decoding = len(photos) / (time.perf_counter() - start)

    start = time.perf_counter()
    for i in range(0, len(images), batch_size):
        engine.encode_photos(images[i:i + batch_size])
    model_only = len(images) / (time.perf_counter() - start)

    engine.encode_text(QUERIES[0])
    start = time.perf_counter()
    for q in QUERIES * 4:
        engine.encode_text(q)
    query_ms = (time.perf_counter() - start) / (len(QUERIES) * 4) * 1000

    return {"photos_per_s_with_decoding": round(with_decoding, 2),
            "photos_per_s_model_only": round(model_only, 2),
            "minutes_per_10k_photos": round(10_000 / with_decoding / 60, 1),
            "query_ms": round(query_ms, 1), "process_ram_gb": _rss_gb()}


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU benchmark of the exported models")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--photos", type=Path, required=True, help="folder with at least a few hundred photos")
    parser.add_argument("--n", type=int, default=200, help="number of photos to time")
    parser.add_argument("--out", type=Path, default=Path("benchmark.json"))
    args = parser.parse_args()

    photos = find_photos(args.photos)[:args.n]
    if len(photos) < 32:
        raise SystemExit(f"Found only {len(photos)} photos in {args.photos}")
    report = {"computer": {"system": platform.platform(), "processor": platform.processor(),
                           "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                           "torch": torch.__version__},
              "photos_timed": len(photos), "models": {}}
    for label, path in available_models(args.models).items():
        print(f"Benchmarking {label} ...")
        report["models"][label] = benchmark(Engine(path, device="cpu"), photos)
        print(json.dumps(report["models"][label], indent=2))
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
