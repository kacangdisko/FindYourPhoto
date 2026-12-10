"""Double-click entry point for FindYourPhoto.

Checks that the exported models are present (downloading models.zip from GitHub
Releases on the first run if needed), picks a free local port, and launches the app
in the user's web browser.
"""

import argparse
import os
import shutil
import socket
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_MODELS_URL = os.environ.get(
    "FINDYOURPHOTO_MODELS_URL",
    "https://github.com/kacangdisko/FindYourPhoto/releases/latest/download/models.zip",
)
INFO_FILE = "findyourphoto.json"


def has_models(models_dir: Path) -> bool:
    """Return True if at least one exported model folder is present."""
    return any(models_dir.glob(f"*/{INFO_FILE}"))


def _print_progress(downloaded: int, total: int | None) -> None:
    mb_done = downloaded / 1_000_000
    if total and total > 0:
        pct = min(100.0, downloaded / total * 100.0)
        mb_total = total / 1_000_000
        print(f"\rDownloading photo search models: {pct:5.1f}% ({mb_done:.0f} / {mb_total:.0f} MB)", end="", flush=True)
    else:
        print(f"\rDownloading photo search models: {mb_done:.0f} MB", end="", flush=True)


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract zip members safely inside `dest`, rejecting path traversal entries."""
    dest_resolved = dest.resolve()
    for info in zf.infolist():
        if info.filename.startswith("__MACOSX/") or info.filename.endswith("/.DS_Store"):
            continue
        target = (dest_resolved / info.filename).resolve()
        try:
            target.relative_to(dest_resolved)
        except ValueError as e:
            raise ValueError(f"Unsafe path in archive: {info.filename}") from e
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _extract_models_zip(zip_path: Path, models_dir: Path) -> None:
    """Extract models.zip whether its top-level entries are `models/...` or `<model>/...`."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [
            n for n in zf.namelist()
            if n and not n.startswith("__MACOSX/") and not n.endswith("/")
        ]
        if not names:
            raise ValueError("The downloaded archive is empty.")
        top_segments = {Path(n).parts[0] for n in names if Path(n).parts}
        if top_segments == {"models"}:
            dest = models_dir.parent
        else:
            dest = models_dir
            dest.mkdir(parents=True, exist_ok=True)
        _safe_extract(zf, dest)


def download_models(url: str, models_dir: Path) -> None:
    """Download and extract models.zip from `url` into `models_dir`."""
    models_dir.parent.mkdir(parents=True, exist_ok=True)
    part_path = models_dir.parent / "models.zip.part"
    print("First-time setup: downloading photo search models (about 1 GB).")
    print("This only happens once. After this, FindYourPhoto works completely offline.")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FindYourPhoto-Launcher"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as out:
            total_hdr = resp.headers.get("Content-Length")
            total = int(total_hdr) if total_hdr and total_hdr.isdigit() else None
            downloaded = 0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                _print_progress(downloaded, total)
        print("\nUnpacking models...")
        _extract_models_zip(part_path, models_dir)
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"Could not download models from {url} (HTTP {e.code}). "
            "Check that models.zip is attached to the latest GitHub Release, or unzip models.zip into this folder manually."
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            "Could not connect to the internet to download the photo search models. "
            "Connect to the internet for first-time setup, or unzip models.zip into this folder manually."
        ) from e
    finally:
        if part_path.exists():
            part_path.unlink(missing_ok=True)

    if not has_models(models_dir):
        raise RuntimeError(
            f"Finished unpacking models.zip, but no model folders with {INFO_FILE} were found in {models_dir}."
        )
    print("Models are ready.")


def pick_free_port(start: int = 7860, tries: int = 20) -> int:
    """Return the first available localhost port starting at `start`."""
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def main() -> None:
    parser = argparse.ArgumentParser(description="Start FindYourPhoto with automatic first-run model setup.")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR, help="Folder containing exported models")
    parser.add_argument("--models-url", default=DEFAULT_MODELS_URL, help="Download URL for models.zip on first run")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or cuda")
    parser.add_argument("--port", type=int, default=7860, help="Preferred local port")
    args = parser.parse_args()

    if not has_models(args.models):
        try:
            download_models(args.models_url, args.models)
        except Exception as e:
            print(f"\nSetup could not finish: {e}", file=sys.stderr)
            raise SystemExit(1)

    from .main import SearchApp, launch

    port = pick_free_port(args.port)
    print(f"Starting FindYourPhoto at http://127.0.0.1:{port} ...")
    print("Your browser will open automatically. Keep this window open while using the app.")
    launch(SearchApp(args.models, args.device).ui(), server_port=port, inbrowser=True)


if __name__ == "__main__":
    main()
