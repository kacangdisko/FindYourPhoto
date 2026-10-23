"""FindYourPhoto: offline search of a photo folder with one English sentence (plan §11).

Run from the repository root:
    python -m app.main --models path/to/models
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")              # everything is loaded from local folders
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no network calls from the UI

import argparse  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402

from .engine import Engine, available_models  # noqa: E402
from .index import PhotoIndex  # noqa: E402
from .photos import thumbnail  # noqa: E402


def reveal(path: Path) -> None:
    """Show a file in the system file manager."""
    system = platform.system()
    if system == "Windows":
        subprocess.Popen(["explorer", "/select,", str(path)])
    elif system == "Darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])


class SearchApp:
    def __init__(self, models_dir: Path, device: str = "auto"):
        self.device = device
        self.models = available_models(models_dir)
        if not self.models:
            raise SystemExit(f"No exported models found in {models_dir}")
        self.engines: dict[str, Engine] = {}
        self.index: PhotoIndex | None = None
        self.engine: Engine | None = None
        self.results: list[Path] = []
        self.selected: Path | None = None

    def _engine(self, label: str) -> Engine:
        if label not in self.engines:
            self.engines[label] = Engine(self.models[label], self.device)
        return self.engines[label]

    def open_folder(self, folder: str, label: str, progress=gr.Progress()) -> str:
        path = Path(folder.strip().strip('"')).expanduser()
        if not path.is_dir():
            return f"Folder not found: `{path}`"
        progress(0, desc="Loading model")
        self.engine = self._engine(label)
        if self.index:
            self.index.close()
        self.index = PhotoIndex(path, self.engine.model_id)
        stats = self.index.update(self.engine, progress=lambda f, msg: progress(f, desc=msg))
        msg = (f"**{stats['total']:,} photos ready** in `{path}` ({self.engine.device.type}). "
               f"New or changed: {stats['indexed']:,} ({stats['seconds'] / 60:.1f} min)")
        if stats["removed"]:
            msg += f", removed: {stats['removed']:,}"
        if stats["failed"]:
            msg += f", unreadable: {stats['failed']:,}"
        return msg + "."

    def _show(self, hits) -> list:
        self.results = [p for p, _ in hits]
        return [(thumbnail(p), f"{p.name} · {score:.3f}") for p, score in hits]

    def search(self, query: str, k: int):
        if not self.index:
            return [], "Open a folder first."
        if not query.strip():
            return [], "Type a description of the photo."
        hits = self.index.search(self.engine.encode_text(query.strip()), int(k))
        return self._show(hits), f"Top {len(hits)} for “{query.strip()}”"

    def select(self, evt: gr.SelectData) -> str:
        self.selected = self.results[evt.index]
        return f"Selected: `{self.selected}`"

    def similar(self, k: int):
        if not (self.index and self.selected):
            return [], "Click a result first."
        vector = self.index.vector(self.selected)
        if vector is None:
            return [], "That photo is not in the index."
        hits = self.index.search(vector, int(k))
        return self._show(hits), f"Photos similar to {self.selected.name}"

    def reveal_selected(self) -> str:
        if not self.selected:
            return "Click a result first."
        reveal(self.selected)
        return f"Opened the folder of `{self.selected.name}`"

    def ui(self) -> gr.Blocks:
        with gr.Blocks(title="FindYourPhoto") as demo:
            gr.Markdown("# FindYourPhoto\nDescribe a photo in one sentence to find it. Everything runs on this computer.")
            with gr.Row():
                folder = gr.Textbox(label="Photo folder", placeholder="e.g. D:/Photos", scale=4)
                model = gr.Dropdown(list(self.models), value=next(iter(self.models)), label="Model", scale=2)
                open_btn = gr.Button("Open and index", variant="primary", scale=1)
            status = gr.Markdown()
            with gr.Row():
                query = gr.Textbox(label="Search", placeholder="e.g. two kids playing on a beach at sunset", scale=5)
                k = gr.Slider(5, 50, value=20, step=5, label="Results", scale=1)
            gallery = gr.Gallery(label="Results", columns=5, height="auto", allow_preview=True)
            info = gr.Markdown()
            with gr.Row():
                similar_btn = gr.Button("Find similar to selected")
                reveal_btn = gr.Button("Show selected in folder")

            open_btn.click(self.open_folder, [folder, model], status)
            query.submit(self.search, [query, k], [gallery, info])
            gallery.select(self.select, None, info)
            similar_btn.click(self.similar, k, [gallery, info])
            reveal_btn.click(self.reveal_selected, None, info)
        return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=Path("models"), help="folder with exported models")
    parser.add_argument("--device", default="auto", help="auto (GPU if available), cpu, mps or cuda")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    SearchApp(args.models, args.device).ui().launch(server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
