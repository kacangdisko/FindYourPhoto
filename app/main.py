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
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402

from .engine import Engine, available_models  # noqa: E402
from .index import PhotoIndex  # noqa: E402
from .photos import EXTENSIONS, thumbnail  # noqa: E402

UI_EVERY = 0.4       # seconds between progress updates in the browser
PREVIEW_EVERY = 2.0  # seconds between refreshes of the "scanning now" strip
RESULT_LIMITS = [10, 20, 30, 50]
DEFAULT_LIMIT = 20

_SYSTEM = platform.system()
FILE_MANAGER = "Finder" if _SYSTEM == "Darwin" else ("File Explorer" if _SYSTEM == "Windows" else "your file manager")
REVEAL_LABEL = (
    "Show in Finder" if _SYSTEM == "Darwin"
    else ("Show in File Explorer" if _SYSTEM == "Windows" else "Open containing folder")
)

_MAC_PICK_SCRIPT = """
on run argv
    set promptText to "Choose a photo folder"
    activate
    if (count of argv) > 0 and item 1 of argv is not "" then
        set targetAlias to missing value
        try
            set targetAlias to (POSIX file (item 1 of argv)) as alias
        end try
        if targetAlias is not missing value then
            return POSIX path of (choose folder with prompt promptText default location targetAlias)
        end if
    end if
    return POSIX path of (choose folder with prompt promptText)
end run
"""

_TK_PICK_SCRIPT = """
import sys
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
initial = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None
picked = filedialog.askdirectory(title="Choose a photo folder", initialdir=initial)
root.destroy()
if picked:
    print(picked)
"""

CSS = """
.fyp-card {border: 1px solid var(--border-color-primary); border-radius: var(--radius-lg);
           padding: 14px 18px !important; background: var(--block-background-fill);}
.fyp-title {font-weight: 600; font-size: var(--text-lg); line-height: 1.35;}
.fyp-detail {color: var(--body-text-color); opacity: .82; margin-top: 4px; line-height: 1.45;}
.fyp-detail code {font-size: .9em; word-break: break-all;}
.fyp-bar {height: 8px; border-radius: 999px; overflow: hidden; margin-top: 10px; background: var(--border-color-primary);}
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

.fyp-header {padding: 4px 2px 2px 2px;}
.fyp-header h1 {margin: 0 0 4px 0; font-size: 1.85rem; font-weight: 650; letter-spacing: -0.02em;}
.fyp-header p {margin: 0; opacity: 0.78; font-size: 0.96rem;}

.fyp-flush {padding: 0 !important; background: transparent !important; border: none !important; box-shadow: none !important;}
.fyp-flush .prose {padding: 0 !important; margin: 0 !important;}

.fyp-panel {
    align-items: center !important;
    padding: 12px 16px !important;
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    background: var(--block-background-fill);
    gap: 12px !important;
}
.fyp-panel button {
    height: 44px !important;
    min-height: 44px !important;
}

.fyp-results-row {
    align-items: center !important;
    justify-content: space-between !important;
    gap: 12px !important;
    padding: 2px 2px 0 2px !important;
}
.fyp-limit-group {
    flex: 0 0 auto !important;
    width: auto !important;
    margin-left: auto !important;
    align-items: center !important;
    gap: 10px !important;
}
.fyp-limit-label {
    font-size: 0.88rem;
    font-weight: 500;
    opacity: 0.78;
    white-space: nowrap;
}
.fyp-results-meta {padding: 2px 0;}
.fyp-results-heading {font-weight: 600; font-size: 1.02rem; line-height: 1.35;}
.fyp-results-sub {font-size: 0.86rem; opacity: 0.75; margin-top: 2px;}

.fyp-selection-row {
    align-items: center !important;
    padding: 10px 14px !important;
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    background: var(--block-background-fill);
    gap: 10px !important;
}
.fyp-selection-row button {
    height: 38px !important;
    min-height: 38px !important;
}
.fyp-selection-text {font-size: 0.9rem; opacity: 0.85; padding: 2px 4px;}
.fyp-selection-text strong {opacity: 1;}

/* Segmented pills for the "Photos to show" limit controller */
.fyp-limit-pills {
    flex: 0 0 auto !important;
    width: auto !important;
    margin-left: auto !important;
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    box-shadow: none !important;
}
.fyp-limit-pills > div,
.fyp-limit-pills fieldset {
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    gap: 10px !important;
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
    box-shadow: none !important;
    width: auto !important;
}
.fyp-limit-pills legend,
.fyp-limit-pills .block-label,
.fyp-limit-pills span[data-testid="block-info"] {
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    opacity: 0.8;
    white-space: nowrap !important;
}
.fyp-limit-pills .wrap {
    display: inline-flex !important;
    flex-wrap: nowrap !important;
    width: auto !important;
    gap: 4px !important;
    padding: 4px !important;
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 12px !important;
    background: var(--block-background-fill) !important;
}
.fyp-limit-pills .wrap label {
    margin: 0 !important;
    padding: 5px 14px !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    background: transparent !important;
    box-shadow: none !important;
    font-weight: 500 !important;
    cursor: pointer !important;
    transition: background-color .15s ease, color .15s ease !important;
}
.fyp-limit-pills .wrap label input[type="radio"] {display: none !important;}
.fyp-limit-pills .wrap label.selected,
.fyp-limit-pills .wrap label:has(input:checked) {
    background: var(--button-primary-background-fill) !important;
    color: var(--button-primary-text-color) !important;
    border-color: var(--button-primary-border-color) !important;
}
.fyp-limit-pills .wrap label.selected span,
.fyp-limit-pills .wrap label:has(input:checked) span {
    color: var(--button-primary-text-color) !important;
}

/* Round photo thumbnails inside the Results Gallery */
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
    if seconds < 1:
        return "less than a second"
    if seconds < 60:
        s = max(1, round(seconds))
        return f"{s} second" + ("" if s == 1 else "s")
    if seconds < 3600:
        m = max(1, round(seconds / 60))
        return f"{m} minute" + ("" if m == 1 else "s")
    return f"{seconds / 3600:.1f} hours"


def join_clauses(parts: list[str]) -> str:
    """Join short status phrases into a natural English sentence fragment."""
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def friendly_model_label(raw_label: str) -> str:
    """Turn exported technical model labels into everyday mode names."""
    low = raw_label.lower()
    if "accurate" in low:
        return "Best accuracy"
    if "fast" in low:
        return "Faster setup"
    return raw_label


def friendly_error_note(raw_error: str) -> str:
    """Translate common Python image-loading errors into plain language."""
    if raw_error.startswith("UnidentifiedImageError"):
        return "file appears damaged or is not a supported image format"
    if raw_error.startswith("PermissionError"):
        return "permission denied when opening this file"
    if raw_error.startswith("FileNotFoundError"):
        return "file was moved or deleted during scanning"
    if raw_error.startswith("DecompressionBombError"):
        return "image is too large to open safely"
    if ": " in raw_error:
        return raw_error.split(": ", 1)[1]
    return raw_error


def _results_header_html(heading: str, subtext: str = "") -> str:
    sub = f'<div class="fyp-results-sub">{subtext}</div>' if subtext else ""
    return f'<div class="fyp-results-meta"><div class="fyp-results-heading">{heading}</div>{sub}</div>'


def _selection_html(text: str) -> str:
    return f'<div class="fyp-selection-text">{text}</div>'


def pick_folder(initial: str = "") -> str | None:
    """Open the system's native folder picker (Finder on macOS, File Explorer on Windows, dialog on Linux)."""
    initial_dir = ""
    if initial and initial.strip():
        candidate = Path(initial.strip().strip("\"'")).expanduser()
        if candidate.is_dir():
            initial_dir = str(candidate.resolve())

    system = platform.system()
    try:
        if system == "Darwin":
            cmd = ["osascript", "-e", _MAC_PICK_SCRIPT]
            if initial_dir:
                cmd.append(initial_dir)
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            picked = res.stdout.strip()
            return str(Path(picked)) if res.returncode == 0 and picked else None

        if system == "Linux":
            if shutil.which("zenity"):
                cmd = ["zenity", "--file-selection", "--directory", "--title=Choose a photo folder"]
                if initial_dir:
                    cmd.append(f"--filename={initial_dir.rstrip('/')}/")
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                picked = res.stdout.strip()
                return str(Path(picked)) if res.returncode == 0 and picked else None
            if shutil.which("kdialog"):
                cmd = ["kdialog", "--getexistingdirectory", initial_dir or str(Path.home()),
                       "--title", "Choose a photo folder"]
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                picked = res.stdout.strip()
                return str(Path(picked)) if res.returncode == 0 and picked else None

        # Windows (and Linux fallback when zenity/kdialog are unavailable):
        # run tkinter in a child process so Tk always executes on a main thread.
        res = subprocess.run(
            [sys.executable, "-c", _TK_PICK_SCRIPT, initial_dir],
            capture_output=True, text=True, check=False,
        )
        picked = res.stdout.strip()
        return str(Path(picked)) if res.returncode == 0 and picked else None
    except OSError:
        return None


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
        self.model_choices = self._build_model_choices()
        self.friendly_names = {internal: display for display, internal in self.model_choices}
        self.engines: dict[str, Engine] = {}
        self.index: PhotoIndex | None = None
        self.engine: Engine | None = None
        self.current_folder: Path | None = None
        self.results: list[Path] = []
        self.selected: Path | None = None
        self.last_search: tuple[str, str, object] | None = None
        self.stop_requested = False

    def _build_model_choices(self) -> list[tuple[str, str]]:
        choices: list[tuple[str, str]] = []
        used: set[str] = set()
        for raw_label in self.models:
            display = friendly_model_label(raw_label)
            if display in used:
                display = raw_label
            used.add(display)
            choices.append((display, raw_label))
        return choices

    def _mode_name(self, label: str) -> str:
        return self.friendly_names.get(label, friendly_model_label(label))

    def _engine(self, label: str) -> Engine:
        if label not in self.engines:
            self.engines[label] = Engine(self.models[label], self.device)
        return self.engines[label]

    # ---- opening and preparing a folder -----------------------------------------------------

    def index_folder(self, folder: str, label: str):
        """Open a folder and prepare its photos for search. Yields {"status": html, "preview": images or None}
        while working, and finally {"status": html, "failures": [(path, error)], "searchable": photos, "stopped": bool}."""
        path = Path(folder.strip().strip("\"'")).expanduser()
        shown = html.escape(str(path))
        if not folder.strip() or not path.is_dir():
            yield {
                "status": card(
                    "Could not find that folder",
                    f"We could not open <code>{shown}</code>. Click <b>Choose folder…</b> to pick an existing folder from your computer.",
                    "error",
                ),
                "failures": [],
                "searchable": 0,
                "stopped": False,
            }
            return

        folder_name = html.escape(path.name or str(path))
        self.stop_requested = False
        self.last_search = None
        self.results = []
        self.selected = None
        if self.index:
            self.index.close()
            self.index = None

        yield {
            "status": card(
                "Starting up photo search…",
                "Getting everything ready. This only takes a few seconds the first time.",
                busy=True,
            ),
            "preview": None,
        }
        self.engine = self._engine(label)
        self.index = PhotoIndex(path, self.engine.model_id)
        self.current_folder = path
        before = len(self.index)
        known = (
            f"{count(before, 'photo')} already ready, so only new or updated photos will be scanned."
            if before else
            "This is the first scan for this folder, so every photo is prepared once. Future visits will be much faster."
        )

        last_ui = last_preview = 0.0
        for event in self.index.update_steps(self.engine, stop=lambda: self.stop_requested):
            now, stage = time.time(), event["stage"]
            if stage == "scan":
                yield {
                    "status": card("Looking for photos…", f"Checking inside <b>{folder_name}</b>. {known}", busy=True),
                    "preview": None,
                }
            elif stage == "check" and now - last_ui > UI_EVERY:
                last_ui = now
                yield {
                    "status": card(
                        "Checking for new or updated photos…",
                        f"Checked {event['done']:,} of {event['total']:,} photos in <b>{folder_name}</b>.",
                        fraction=event["done"] / max(event["total"], 1),
                    ),
                    "preview": None,
                }
            elif stage == "embed" and (now - last_ui > UI_EVERY or event["done"] == event["total"]):
                last_ui = now
                preview = None
                if now - last_preview > PREVIEW_EVERY and event["images"]:
                    last_preview, preview = now, event["images"][:8]
                pct = int(round(event["done"] / max(event["total"], 1) * 100))
                yield {
                    "status": card(
                        f"Preparing {count(event['total'], 'photo')} ({event['done']:,} done, {pct}%)",
                        f"About {duration(event['eta'])} left. You can pause anytime and pick up right where you left off.",
                        fraction=event["done"] / event["total"],
                    ),
                    "preview": preview,
                }
            elif stage == "done":
                yield {
                    "status": self._summary(event, folder_name),
                    "failures": self.index.failures(),
                    "searchable": event["total"],
                    "stopped": event["stopped"],
                }

    def _summary(self, stats: dict, folder_name: str) -> str:
        parts = []
        if stats["indexed"]:
            parts.append(f"added {count(stats['indexed'], 'new or updated photo')} in {duration(stats['seconds'])}")
        if stats["removed"]:
            parts.append(f"removed {count(stats['removed'], 'deleted photo')}")
        if stats["failed"]:
            parts.append(f"skipped {count(stats['failed'], 'file')} that could not be opened")
        if parts:
            summary_sentence = join_clauses(parts)
            changes = summary_sentence[0].upper() + summary_sentence[1:] + "."
        else:
            changes = f"All photos in <b>{folder_name}</b> are up to date."

        if stats["stopped"]:
            ready_text = count(stats["total"], "photo")
            left_text = count(stats["remaining"], "photo")
            can_search = "You can search the ready photos now, or click" if stats["total"] else "Click"
            return card(
                f"Scan paused with {ready_text} ready to search",
                f"There are {left_text} left in <b>{folder_name}</b>. {can_search} <b>Resume scan</b> whenever you want to finish the rest.",
                "warn",
            )
        if not stats["total"]:
            types = ", ".join(sorted(e.lstrip(".").upper() for e in EXTENSIONS))
            return card(
                "No photos found in this folder",
                f"We did not find any supported photos in <b>{folder_name}</b> or its subfolders ({types}). Try choosing a different folder.",
                "warn",
            )
        return card(f"{count(stats['total'], 'photo')} ready to search", changes, "ready")

    def request_stop(self) -> None:
        self.stop_requested = True

    # ---- searching --------------------------------------------------------------------------

    def _show(self, hits) -> list:
        self.results = [p for p, _ in hits]
        self.selected = None
        return [(thumbnail(p), p.name) for p, _ in hits]

    def _default_selection_prompt(self) -> str:
        return _selection_html(f"Click any photo below to find similar ones or open it in {FILE_MANAGER}.")

    def _render_hits(self, kind: str, subject: str, vector, k: int):
        hits = self.index.search(vector, int(k))
        items = self._show(hits)
        if kind == "text":
            match_word = "match" if len(hits) == 1 else "matches"
            heading = f"Showing {len(hits)} closest {match_word} for “{html.escape(subject)}”."
        else:
            heading = f"Showing {len(hits)} photos that look like {html.escape(subject)}."
        sub = f"Best matches appear first. Click any photo to find similar ones or open it in {FILE_MANAGER}."
        return (
            items,
            _results_header_html(heading, sub),
            self._default_selection_prompt(),
            gr.update(interactive=False),
            gr.update(interactive=False),
        )

    def search(self, query: str, k: int):
        if not self.index:
            return (
                [],
                _results_header_html("Choose a photo folder first", "Pick a folder above before searching your photos."),
                self._default_selection_prompt(),
                gr.update(interactive=False),
                gr.update(interactive=False),
            )
        cleaned = (query or "").strip()
        if not cleaned:
            return (
                [],
                _results_header_html("Describe a photo to search", "Type a few words describing what you are looking for, then press Enter."),
                self._default_selection_prompt(),
                gr.update(interactive=False),
                gr.update(interactive=False),
            )
        vector = self.engine.encode_text(cleaned)
        self.last_search = ("text", cleaned, vector)
        return self._render_hits("text", cleaned, vector, int(k))

    def change_limit(self, k: int):
        if not (self.index and self.last_search):
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        kind, subject, vector = self.last_search
        return self._render_hits(kind, subject, vector, int(k))

    def select(self, evt: gr.SelectData):
        if evt.index is None or evt.index >= len(self.results):
            return self._default_selection_prompt(), gr.update(interactive=False), gr.update(interactive=False)
        self.selected = self.results[evt.index]
        parent_name = html.escape(self.selected.parent.name or str(self.selected.parent))
        name = html.escape(self.selected.name)
        return (
            _selection_html(f"Selected <strong>{name}</strong> in {parent_name}."),
            gr.update(interactive=True),
            gr.update(interactive=True),
        )

    def similar(self, k: int):
        if not (self.index and self.selected):
            return (
                gr.skip(),
                gr.skip(),
                _selection_html("Select a photo from the results first."),
                gr.update(interactive=False),
                gr.update(interactive=False),
            )
        vector = self.index.vector(self.selected)
        if vector is None:
            return (
                gr.skip(),
                gr.skip(),
                _selection_html("We could not find that photo anymore. Try clicking Refresh above."),
                gr.update(interactive=False),
                gr.update(interactive=False),
            )
        name = self.selected.name
        self.last_search = ("similar", name, vector)
        return self._render_hits("similar", name, vector, int(k))

    def reveal_selected(self) -> str:
        if not self.selected:
            return _selection_html("Select a photo from the results first.")
        reveal(self.selected)
        return _selection_html(f"Opened <strong>{html.escape(self.selected.name)}</strong> in {FILE_MANAGER}.")

    # ---- interface --------------------------------------------------------------------------

    def ui(self) -> gr.Blocks:
        blocks = {"title": "FindYourPhoto"}
        if _accepts(gr.Blocks.__init__, "css"):  # Gradio 5; Gradio 6 takes css in launch()
            blocks["css"] = CSS
            blocks["theme"] = gr.themes.Monochrome(primary_hue="stone")

        html_flush = {"elem_classes": ["fyp-flush"]}
        if _accepts(gr.HTML.__init__, "padding"):
            html_flush["padding"] = False
        if _accepts(gr.HTML.__init__, "container"):
            html_flush["container"] = False

        with gr.Blocks(**blocks) as demo:
            gr.HTML(
                '<div class="fyp-header">'
                '<h1>FindYourPhoto</h1>'
                '<p>Find any photo just by describing it. Everything stays private and offline on your computer.</p>'
                '</div>',
                **html_flush,
            )

            # Step 1: Folder selection & search mode
            with gr.Row(equal_height=False, elem_classes=["fyp-panel"]):
                browse_btn = gr.Button("Choose folder…", variant="primary", scale=2)
                folder = gr.Textbox(
                    label="Selected folder",
                    placeholder="Click Choose folder to pick where your photos are stored",
                    container=False,
                    scale=5,
                )
                model = gr.Dropdown(
                    choices=self.model_choices,
                    value=self.model_choices[0][1],
                    label="Search mode",
                    container=False,
                    scale=2,
                )
                action_btn = gr.Button("Refresh", variant="secondary", scale=1, visible=False)
                stop_btn = gr.Button("Pause", variant="stop", scale=1, visible=False)

            status = gr.HTML(
                card(
                    "Choose a photo folder to get started",
                    "Click <b>Choose folder…</b> to pick where your photos are stored. "
                    "The first scan takes a little while, and after that opening the folder is almost instant.",
                ),
                **html_flush,
            )
            preview = gr.Gallery(
                label="Scanning now",
                columns=8,
                height=140,
                visible=False,
                allow_preview=False,
                show_label=True,
            )
            with gr.Accordion("Files that could not be opened", open=False, visible=False) as failed_box:
                failed_md = gr.Markdown()

            # Step 2: Clean, uninterrupted search bar
            with gr.Row(equal_height=False, elem_classes=["fyp-panel"]):
                query = gr.Textbox(
                    label="Describe the photo you are looking for",
                    placeholder="Choose a photo folder above first",
                    interactive=False,
                    container=False,
                    scale=6,
                )
                search_btn = gr.Button("Search photos", variant="primary", interactive=False, scale=1)

            # Step 3: Results header + intuitive segmented results limit pills
            with gr.Row(equal_height=False, elem_classes=["fyp-results-row"]):
                results_header = gr.HTML(
                    _results_header_html(
                        "Search results",
                        "Choose a folder above, then describe any photo to see matching results here.",
                    ),
                    scale=4,
                    **html_flush,
                )
                with gr.Row(equal_height=False, elem_classes=["fyp-limit-group"]):
                    gr.HTML('<div class="fyp-limit-label">Photos to show</div>', scale=0, min_width=105, **html_flush)
                    k = gr.Radio(
                        choices=[(str(n), n) for n in RESULT_LIMITS],
                        value=DEFAULT_LIMIT,
                        label="Photos to show",
                        show_label=False,
                        container=False,
                        elem_classes=["fyp-limit-pills"],
                        scale=0,
                        min_width=220,
                    )

            # Selected photo action bar right above the gallery (no scrolling past 50 photos)
            with gr.Row(elem_classes=["fyp-selection-row"]):
                selection_info = gr.HTML(self._default_selection_prompt(), scale=4, **html_flush)
                similar_btn = gr.Button("Find similar photos", interactive=False, scale=1)
                reveal_btn = gr.Button(REVEAL_LABEL, interactive=False, scale=1)

            gallery = gr.Gallery(
                label="Results",
                show_label=False,
                columns=5,
                height="auto",
                allow_preview=True,
            )

            busy = [browse_btn, folder, action_btn, stop_btn, model, query, search_btn]

            def controls(
                running: bool,
                searchable: bool,
                *,
                action_visible: bool = False,
                action_label: str = "Refresh",
                action_variant: str = "secondary",
            ):
                return {
                    browse_btn: gr.update(interactive=not running),
                    folder: gr.update(interactive=not running),
                    action_btn: gr.update(
                        visible=(not running) and action_visible,
                        interactive=not running,
                        value=action_label,
                        variant=action_variant,
                    ),
                    stop_btn: gr.update(visible=running, interactive=True, value="Pause"),
                    model: gr.update(interactive=not running),
                    query: gr.update(
                        interactive=searchable,
                        placeholder="e.g. two kids playing on a beach at sunset" if searchable
                        else ("Waiting for photos to finish scanning…" if running else "Choose a photo folder above first"),
                    ),
                    search_btn: gr.update(interactive=searchable),
                }

            def run_index(folder_text, label):
                yield {
                    **controls(True, False),
                    preview: gr.update(value=None, visible=False),
                    failed_box: gr.update(visible=False),
                    gallery: None,
                    results_header: _results_header_html(
                        "Getting your photos ready…",
                        "Results will be available as soon as scanning finishes or is paused.",
                    ),
                    selection_info: self._default_selection_prompt(),
                    similar_btn: gr.update(interactive=False),
                    reveal_btn: gr.update(interactive=False),
                }
                searchable = False
                stopped = False
                has_valid_folder = False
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
                        stopped = out.get("stopped", False)
                        has_valid_folder = self.index is not None
                        header_update = (
                            _results_header_html(
                                "Ready to search",
                                "Type a description above and press Enter to find matching photos.",
                            )
                            if searchable else
                            _results_header_html(
                                "Search results",
                                "Choose a folder with supported photos above to start searching.",
                            )
                        )
                        yield {
                            status: out["status"],
                            preview: gr.update(visible=False),
                            failed_box: gr.update(
                                visible=bool(failures),
                                label=f"{count(len(failures), 'file')} could not be opened (skipped)",
                            ),
                            failed_md: "\n".join(
                                f"- `{p}`: {friendly_error_note(e)}" for p, e in failures[:200]
                            ),
                            results_header: header_update,
                        }
                except Exception as e:  # show the problem instead of a frozen page
                    yield {
                        status: card(
                            "Something went wrong",
                            f"We ran into a problem while opening this folder. Try choosing it again. ({html.escape(str(e))})",
                            "error",
                        ),
                    }

                if stopped:
                    yield controls(False, searchable, action_visible=True, action_label="Resume scan", action_variant="primary")
                elif has_valid_folder:
                    yield controls(False, searchable, action_visible=True, action_label="Refresh", action_variant="secondary")
                else:
                    yield controls(False, False, action_visible=bool((folder_text or "").strip()), action_label="Open", action_variant="primary")

            picked_folder = gr.State(None)

            def pick_only(current_folder):
                picked = pick_folder(current_folder)
                if not picked:
                    return None, gr.skip()
                return picked, picked

            def open_if_picked(picked, label):
                if not picked:
                    yield {status: gr.skip()}
                    return
                yield from run_index(picked, label)

            def on_folder_typed(text):
                cleaned = (text or "").strip()
                if not cleaned:
                    return gr.update(visible=False)
                if self.current_folder and Path(cleaned.strip("\"'")).expanduser().resolve() == self.current_folder.resolve():
                    return gr.update(visible=True, value="Refresh", variant="secondary")
                return gr.update(visible=True, value="Open", variant="primary")

            def pause():
                self.request_stop()
                return gr.update(value="Pausing…", interactive=False)

            def model_changed(label):
                if not self.index:
                    return {status: gr.skip()}
                mode_name = html.escape(self._mode_name(label))
                folder_name = html.escape(self.current_folder.name if self.current_folder else "this folder")
                return {
                    **controls(False, False, action_visible=True, action_label="Apply mode", action_variant="primary"),
                    status: card(
                        f"Switched to {mode_name}",
                        f"Click <b>Apply mode</b> to update <b>{folder_name}</b> with this setting.",
                        "warn",
                    ),
                }

            index_outputs = busy + [
                status, preview, failed_box, failed_md,
                gallery, results_header, selection_info, similar_btn, reveal_btn,
            ]
            search_outputs = [gallery, results_header, selection_info, similar_btn, reveal_btn]

            browse_btn.click(
                pick_only, [folder], [picked_folder, folder], show_progress="hidden",
            ).then(
                open_if_picked, [picked_folder, model], index_outputs, show_progress="hidden",
            )
            action_btn.click(run_index, [folder, model], index_outputs, show_progress="hidden")
            folder.submit(run_index, [folder, model], index_outputs, show_progress="hidden")
            folder.input(on_folder_typed, folder, action_btn, show_progress="hidden")
            stop_btn.click(pause, None, stop_btn, show_progress="hidden")
            model.change(model_changed, model, busy + [status], show_progress="hidden")

            query.submit(self.search, [query, k], search_outputs, show_progress="hidden")
            search_btn.click(self.search, [query, k], search_outputs, show_progress="hidden")
            k.change(self.change_limit, k, search_outputs, show_progress="hidden")
            gallery.select(self.select, None, [selection_info, similar_btn, reveal_btn], show_progress="hidden")
            similar_btn.click(self.similar, k, search_outputs, show_progress="hidden")
            reveal_btn.click(self.reveal_selected, None, selection_info, show_progress="hidden")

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
