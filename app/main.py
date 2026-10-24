"""FindYourPhoto: offline search of a photo folder with one English sentence (plan §11).

Run from the repository root:
    python -m app.main --models path/to/models
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")              # everything is loaded from local folders
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no network calls from the UI

import argparse  # noqa: E402
import html  # noqa: E402
import inspect  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402

from .engine import Engine, available_models  # noqa: E402
from .index import PhotoIndex  # noqa: E402
from .photos import EXTENSIONS, INDEX_DIR, thumbnail  # noqa: E402

DEVICE_NAMES = {"mps": "Apple GPU", "cuda": "NVIDIA GPU", "cpu": "CPU"}
UI_EVERY = 0.4       # seconds between progress updates in the browser
PREVIEW_EVERY = 2.0  # seconds between refreshes of the "just indexed" strip

# THEME_PATH = Path(__file__).with_name("midnight.json")
# THEME = gr.Theme.load(str(THEME_PATH)) if THEME_PATH.exists() else gr.themes.Default()

CSS = """
.fyp-card {border: 1px solid var(--border-color-primary); border-radius: var(--radius-lg);
           padding: 12px 16px; background: var(--block-background-fill);}
.fyp-title {font-weight: 600; font-size: var(--text-lg);}
.fyp-detail {color: var(--body-text-color); opacity: .8; margin-top: 4px;}
.fyp-detail code {font-size: .9em; word-break: break-all;}
.fyp-bar {height: 8px; border-radius: 4px; overflow: hidden; margin-top: 10px; background: var(--border-color-primary);}
.fyp-bar > div {height: 100%; background: var(--color-accent); transition: width .3s;}
.fyp-busy > div {width: 30%; animation: fyp-slide 1.2s ease-in-out infinite;}
@keyframes fyp-slide {from {margin-left: -30%;} to {margin-left: 100%;}}
:root, .dark {
    --radius-sm: 8px !important;
    --radius-md: 12px !important;
    --radius-lg: 16px !important;
    --radius-xl: 20px !important;
    --block-radius: 16px !important;
    --input-radius: 12px !important;
    --button-large-radius: 12px !important;
    --button-small-radius: 10px !important;
}

/* Also round the photo thumbnails inside the Results Gallery */
.gallery-item, .thumbnail-item, .thumbnail-item img {
    border-radius: 12px !important;
    overflow: hidden !important;
}
"""


def card(title: str, detail: str = "", tone: str = "info", fraction: float | None = None, busy: bool = False) -> str:
    """Status panel: a title, an optional progress bar (`busy` = running, length unknown) and a detail line."""
    bar = ""
    if busy:
        bar = '<div class="fyp-bar fyp-busy"><div></div></div>'
    elif fraction is not None:
        bar = f'<div class="fyp-bar"><div style="width:{fraction * 100:.1f}%"></div></div>'
    return (f'<div class="fyp-card fyp-{tone}"><div class="fyp-title">{title}</div>{bar}'
            f'<div class="fyp-detail">{detail}</div></div>')


def count(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def reveal(path: Path) -> None:
    """Show a file in the system file manager."""
    system = platform.system()
    if system == "Windows":
        subprocess.Popen(["explorer", "/select,", str(path)])
    elif system == "Darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])


def _accepts(fn, name: str) -> bool:
    return name in inspect.signature(fn).parameters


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
        self.stop_requested = False

    def _engine(self, label: str) -> Engine:
        if label not in self.engines:
            self.engines[label] = Engine(self.models[label], self.device)
        return self.engines[label]

    # ---- opening and indexing a folder -------------------------------------------------------

    def index_folder(self, folder: str, label: str):
        """Open a folder and bring its index up to date. Yields {"status": html, "preview": images or None}
        while working, and finally {"status": html, "failures": [(path, error)], "searchable": photos}."""
        path = Path(folder.strip().strip("\"'")).expanduser()
        shown = html.escape(str(path))
        if not folder.strip() or not path.is_dir():
            yield {"status": card("Folder not found", f"<code>{shown}</code> is not a folder on this computer. "
                                  "On a Mac, select the folder in Finder and press Option-Command-C to copy its path.",
                                  "error"), "failures": [], "searchable": 0}
            return
        self.stop_requested = False
        if self.index:
            self.index.close()
            self.index = None

        yield {"status": card(f"Loading the {html.escape(label)} model", "A few seconds the first time.", busy=True),
               "preview": None}
        self.engine = self._engine(label)
        device = DEVICE_NAMES.get(self.engine.device.type, self.engine.device.type)
        self.index = PhotoIndex(path, self.engine.model_id)
        before = len(self.index)
        known = (f"{count(before, 'photo')} already indexed; only new or changed photos will be processed."
                 if before else "This folder has no index for this model yet, so every photo is processed once. "
                                "Later visits only process new or changed photos.")

        last_ui = last_preview = 0.0
        for event in self.index.update_steps(self.engine, stop=lambda: self.stop_requested):
            now, stage = time.time(), event["stage"]
            if stage == "scan":
                yield {"status": card("Looking for photos", f"In <code>{shown}</code>. {known}", busy=True),
                       "preview": None}
            elif stage == "check" and now - last_ui > UI_EVERY:
                last_ui = now
                yield {"status": card("Checking for new or changed photos",
                                      f"{event['done']:,} of {event['total']:,} photos checked. {known}",
                                      fraction=event["done"] / max(event["total"], 1)), "preview": None}
            elif stage == "embed" and (now - last_ui > UI_EVERY or event["done"] == event["total"]):
                last_ui = now
                preview = None
                if now - last_preview > PREVIEW_EVERY and event["images"]:
                    last_preview, preview = now, event["images"][:8]
                yield {"status": card(f"Indexing {count(event['total'], 'photo')}",
                                      f"{event['done']:,} of {event['total']:,} done · {event['rate']:.0f} photos/s "
                                      f"on the {device} · about {duration(event['eta'])} left. "
                                      "You can pause at any time; nothing done so far is lost.",
                                      fraction=event["done"] / event["total"]), "preview": preview}
            elif stage == "done":
                yield {"status": self._summary(event, label, device, shown), "failures": self.index.failures(),
                       "searchable": event["total"]}

    def _summary(self, stats: dict, label: str, device: str, shown: str) -> str:
        parts = []
        if stats["indexed"]:
            parts.append(f"{count(stats['indexed'], 'new or changed photo')} indexed in {duration(stats['seconds'])}")
        if stats["removed"]:
            parts.append(f"{count(stats['removed'], 'deleted photo')} removed")
        if stats["failed"]:
            parts.append(f"{count(stats['failed'], 'file')} could not be read (listed below)")
        changes = "; ".join(parts) + ". " if parts else "Nothing new since the last visit. "
        where = (f"{html.escape(label)} on the {device} · index {self.index.size_mb():.1f} MB in "
                 f"<code>{shown}/{INDEX_DIR}</code>")
        if stats["stopped"]:
            return card(f"Paused: {count(stats['total'], 'photo')} searchable, {stats['remaining']:,} still to index",
                        f"{changes}Press <b>Open folder</b> again to continue where it stopped. {where}", "warn")
        if not stats["total"]:
            types = ", ".join(sorted(e.lstrip(".") for e in EXTENSIONS))
            return card("No photos found", f"Nothing to search in <code>{shown}</code> or its subfolders. "
                        f"Supported types: {types}.", "warn")
        return card(f"Ready: {count(stats['total'], 'photo')} searchable", f"{changes}{where}", "ready")

    def request_stop(self) -> None:
        self.stop_requested = True

    # ---- searching --------------------------------------------------------------------------

    def _show(self, hits) -> list:
        self.results = [p for p, _ in hits]
        self.selected = None
        return [(thumbnail(p), f"{p.name} · {score:.3f}") for p, score in hits]

    def search(self, query: str, k: int):
        if not self.index:
            return [], "Open a folder first."
        if not query.strip():
            return [], "Type a description of the photo."
        start = time.time()
        hits = self.index.search(self.engine.encode_text(query.strip()), int(k))
        took = time.time() - start
        return self._show(hits), (f"Top {len(hits)} for “{html.escape(query.strip())}” ({took:.2f} s). "
                                  "Click a photo to select it.")

    def select(self, evt: gr.SelectData) -> str:
        self.selected = self.results[evt.index]
        return f"Selected `{self.selected.name}` in `{self.selected.parent}`"

    def similar(self, k: int):
        if not (self.index and self.selected):
            return [], "Click a result first."
        vector = self.index.vector(self.selected)
        if vector is None:
            return [], "That photo is not in the index."
        name = self.selected.name
        return self._show(self.index.search(vector, int(k))), f"Photos similar to {name}"

    def reveal_selected(self) -> str:
        if not self.selected:
            return "Click a result first."
        reveal(self.selected)
        return f"Opened the folder of `{self.selected.name}`"

    # ---- interface --------------------------------------------------------------------------

    def ui(self) -> gr.Blocks:
        blocks = {"title": "FindYourPhoto"}
        if _accepts(gr.Blocks.__init__, "css"):  # Gradio 5; Gradio 6 takes css in launch()
            blocks["css"] = CSS
            blocks["theme"] = gr.themes.Monochrome(primary_hue="stone")
        with gr.Blocks(**blocks) as demo:
            gr.Markdown(
                '<h1 style="margin-bottom: 2px;">FindYourPhoto</h1>'
                '<p style="margin-top: 0; opacity: 0.8;">Describe a photo in one sentence to find it. Everything runs locally!</p>'
            )
            with gr.Row(equal_height=True):
                folder = gr.Textbox(label="Photo folder", placeholder="Paste a folder path, e.g. /Users/you/Pictures",
                                    scale=4)
                model = gr.Dropdown(list(self.models), value=next(iter(self.models)), label="Model", scale=2)
                open_btn = gr.Button("Open folder", variant="primary", scale=1)
                stop_btn = gr.Button("Pause indexing", variant="stop", scale=1, visible=False)
            status = gr.HTML(card("No folder open", "Paste the path of a photo folder and press <b>Open folder</b>. "
                                  "The first visit indexes every photo; later visits only process new or changed ones."))
            preview = gr.Gallery(label="Just indexed", columns=8, height=140, visible=False,
                                 allow_preview=False, show_label=True)
            with gr.Accordion("Files that could not be read", open=False, visible=False) as failed_box:
                failed_md = gr.Markdown()

            with gr.Row(equal_height=True):
                query = gr.Textbox(label="Search", placeholder="Open a folder first", interactive=False, scale=5)
                k = gr.Slider(5, 50, value=20, step=5, label="Results", scale=1)
                search_btn = gr.Button("Search", interactive=False, scale=1)
            gallery = gr.Gallery(label="Results", columns=5, height="auto", allow_preview=True)
            info = gr.Markdown()
            with gr.Row():
                similar_btn = gr.Button("Find similar to selected")
                reveal_btn = gr.Button("Show selected in folder")

            busy = [open_btn, stop_btn, model, query, search_btn]

            def controls(running: bool, searchable: bool):
                return {open_btn: gr.update(interactive=not running),
                        stop_btn: gr.update(visible=running, interactive=True, value="Pause indexing"),
                        model: gr.update(interactive=not running),
                        query: gr.update(interactive=searchable,
                                         placeholder="e.g. two kids playing on a beach at sunset" if searchable
                                         else "Open a folder first"),
                        search_btn: gr.update(interactive=searchable)}

            def run_index(folder_text, label):
                yield {**controls(True, False), preview: gr.update(value=None, visible=False),
                       failed_box: gr.update(visible=False), gallery: None, info: ""}
                searchable = False
                try:
                    for out in self.index_folder(folder_text, label):
                        if "searchable" not in out:  # still working
                            update = {status: out["status"]}
                            if out["preview"] is not None:
                                update[preview] = gr.update(value=out["preview"], visible=True)
                            yield update
                            continue
                        failures = out["failures"]
                        searchable = out["searchable"] > 0
                        yield {status: out["status"], preview: gr.update(visible=False),
                               failed_box: gr.update(visible=bool(failures),
                                                     label=f"Files that could not be read ({len(failures)})"),
                               failed_md: "\n".join(f"- `{p}`: {e}" for p, e in failures[:200])}
                except Exception as e:  # show the problem instead of a frozen page
                    yield {status: card("Something went wrong", html.escape(f"{type(e).__name__}: {e}"), "error")}
                yield controls(False, searchable)

            def pause():
                self.request_stop()
                return gr.update(value="Pausing after this batch…", interactive=False)

            def model_changed(label):
                if not self.index:
                    return {}
                return {**controls(False, False),
                        status: card(f"Model changed to {html.escape(label)}",
                                     "Press <b>Open folder</b> to use it. Each model keeps its own index.", "warn")}

            outputs = busy + [status, preview, failed_box, failed_md, gallery, info]
            open_btn.click(run_index, [folder, model], outputs)
            folder.submit(run_index, [folder, model], outputs)
            stop_btn.click(pause, None, stop_btn)
            model.change(model_changed, model, busy + [status])
            query.submit(self.search, [query, k], [gallery, info])
            search_btn.click(self.search, [query, k], [gallery, info])
            gallery.select(self.select, None, info)
            similar_btn.click(self.similar, k, [gallery, info])
            reveal_btn.click(self.reveal_selected, None, info)
        return demo


def launch(demo: gr.Blocks, **kwargs) -> None:
    if _accepts(gr.Blocks.launch, "css"):
        kwargs["css"] = CSS
        kwargs["theme"] = gr.themes.Monochrome(primary_hue="stone")
    demo.launch(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=Path("models"), help="folder with exported models")
    parser.add_argument("--device", default="auto", help="auto (GPU if available), cpu, mps or cuda")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    launch(SearchApp(args.models, args.device).ui(), server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
