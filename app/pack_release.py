"""Build the clean end-user release archive: FindYourPhoto-App.zip.

Unzipping FindYourPhoto-App.zip reveals a single FindYourPhoto folder showing only
the macOS and Windows double-click launchers, with all runtime code tucked inside a
hidden .runtime directory.

Run from the repository root:
    python -m app.pack_release
"""

import argparse
import stat
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "FindYourPhoto-App.zip"
BUNDLE_ROOT = "FindYourPhoto"

LAUNCHERS = [
    ("Start FindYourPhoto (Mac).command", True),
    ("Start FindYourPhoto (Windows).bat", False),
]

RUNTIME_FILES = [
    "app/__init__.py",
    "app/engine.py",
    "app/index.py",
    "app/launcher.py",
    "app/main.py",
    "app/photos.py",
    "app/requirements.txt",
    "src/__init__.py",
    "src/config.py",
    "src/corruptions.py",
    "src/data.py",
    "src/models.py",
    "src/prep.py",
]

DOS_HIDDEN = 0x02
DOS_DIR = 0x10


def _add_dir(zf: zipfile.ZipFile, arcname: str, hidden: bool = False) -> None:
    if not arcname.endswith("/"):
        arcname += "/"
    info = zipfile.ZipInfo(arcname)
    info.create_system = 3  # Unix permissions in upper 16 bits, DOS attributes in lower 8 bits
    info.external_attr = (stat.S_IFDIR | 0o755) << 16 | DOS_DIR | (DOS_HIDDEN if hidden else 0)
    zf.writestr(info, b"")


def _add_file(zf: zipfile.ZipFile, src: Path, arcname: str, *, executable: bool = False, hidden: bool = False) -> None:
    data = src.read_bytes()
    if src.suffix.lower() == ".bat":
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    info = zipfile.ZipInfo(arcname)
    info.create_system = 3
    info.compress_type = zipfile.ZIP_DEFLATED
    mode = 0o755 if executable else 0o644
    info.external_attr = (stat.S_IFREG | mode) << 16 | (DOS_HIDDEN if hidden else 0)
    zf.writestr(info, data)


def build_release_zip(out_path: Path = DEFAULT_OUT, repo_root: Path = ROOT) -> Path:
    missing = [rel for rel, _ in LAUNCHERS if not (repo_root / rel).is_file()]
    missing += [rel for rel in RUNTIME_FILES if not (repo_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expected files: {', '.join(missing)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _add_dir(zf, BUNDLE_ROOT, hidden=False)
        for rel, executable in LAUNCHERS:
            _add_file(zf, repo_root / rel, f"{BUNDLE_ROOT}/{rel}", executable=executable, hidden=False)

        _add_dir(zf, f"{BUNDLE_ROOT}/.runtime", hidden=True)
        _add_dir(zf, f"{BUNDLE_ROOT}/.runtime/app", hidden=True)
        _add_dir(zf, f"{BUNDLE_ROOT}/.runtime/src", hidden=True)
        for rel in RUNTIME_FILES:
            _add_file(zf, repo_root / rel, f"{BUNDLE_ROOT}/.runtime/{rel}", executable=False, hidden=True)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FindYourPhoto-App.zip for GitHub Releases.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output zip file path")
    args = parser.parse_args()

    out = build_release_zip(args.out)
    size_kb = out.stat().st_size / 1024
    print(f"Built {out} ({size_kb:.1f} KB)")
    print("Attach this file (alongside models.zip) to your GitHub Release.")


if __name__ == "__main__":
    main()
