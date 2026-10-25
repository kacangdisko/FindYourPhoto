"""Known-item search user study (plan §12), run on the experimenter's laptop.

Each trial shows a target photo for 10 s, hides it, gives a 30 s distraction task, then the participant has
2 minutes to find it in the 10k study gallery, either by searching with FindYourPhoto or by browsing pages
of thumbnails. Every action is appended to study_logs/<participant>.jsonl for notebook 07.

    python -m app.study --models models --gallery study_gallery --key study_gallery_key.csv
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import argparse  # noqa: E402
import csv  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402

from .engine import Engine, available_models  # noqa: E402
from .index import PhotoIndex  # noqa: E402
from .main import CSS, _accepts, card, launch  # noqa: E402
from .photos import find_photos, thumbnail  # noqa: E402

MEMORISE, DISTRACT, LIMIT = 10, 30, 120  # seconds (plan §12)
MAX_QUERIES = 4                          # the first query plus up to 3 reformulations
N_SEARCH, N_BROWSE = 6, 2                # scored trials per condition, after one practice search
PAGE = 48                                # thumbnails per browsing page
SHOWN = 20                               # search results shown

SUS = [  # System Usability Scale (Brooke, 1996); odd items positive, even items negative
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]
LIKERT = {
    "useful": "The search results helped me find the photo I remembered.",
    "trust": "I trusted that the photo would appear in the results if I described it well.",
    "would_use": "I would use a tool like this for my own photo collection.",
}
EASIER = ["Searching", "Browsing", "No difference"]
COLLECTION = ["Under 1,000", "1,000–10,000", "10,000–50,000", "Over 50,000", "Don't know"]
SCALE = ["1", "2", "3", "4", "5"]

INSTRUCTIONS = f"""
**How each round works**

1. A photo appears for **{MEMORISE} seconds**. Remember it as well as you can.
2. It disappears, and you count backwards out loud for **{DISTRACT} seconds**.
3. You then have **{LIMIT // 60} minutes** to find it among 10,000 photos, in one of two ways:
   - **Search:** describe the photo in your own words and press Enter. You can change the description up to
     {MAX_QUERIES - 1} times.
   - **Browse:** look through pages of thumbnails, like a camera roll.
4. Click the photo you think it is, then press **This is my photo**. If it is wrong you can keep looking.
   If you cannot find it, press **Give up**.

The first round is a practice round and is not scored. There are {1 + N_SEARCH + N_BROWSE} rounds in total,
about 25 minutes. Nothing about you is recorded except an anonymous participant number, what you type and
your answers to a short questionnaire at the end.
"""


def plan_trials(participant: str, targets: list[str]) -> list[dict]:
    """A practice search trial, then a block of browsing trials and a block of search trials.

    The order of the blocks alternates with the participant number (counterbalancing). The plan is fixed by
    the participant id, so an interrupted session continues with the same targets.
    """
    number = int(re.sub(r"\D", "", participant) or 0)
    rng = random.Random(f"findyourphoto-study-{participant}")
    picked = rng.sample(sorted(targets), 1 + N_SEARCH + N_BROWSE)
    search = [{"condition": "search", "target": t} for t in picked[1:1 + N_SEARCH]]
    browse = [{"condition": "browse", "target": t} for t in picked[1 + N_SEARCH:]]
    blocks = browse + search if number % 2 else search + browse
    trials = [{"condition": "search", "target": picked[0], "practice": True}]
    trials += [{**t, "practice": False} for t in blocks]
    return [{**t, "trial": i, "countdown_from": rng.randint(300, 999)} for i, t in enumerate(trials)]


class Log:
    """One JSON object per line, appended and flushed immediately, so a crash loses nothing."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def write(self, event: str, **fields) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps({"time": round(time.time(), 3), "event": event, **fields}) + "\n")


class Study:
    def __init__(self, engine: Engine, index: PhotoIndex, targets: list[str], logs: Path):
        self.engine, self.index, self.targets, self.logs = engine, index, targets, logs
        self.photos = [p.name for p in find_photos(index.folder)]  # browsing order: by file name
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.participant, self.log, self.trials = None, None, []
        self.i, self.phase, self.phase_start = 0, "setup", 0.0
        self.shown: list[str] = []
        self.selected: str | None = None
        self.queries = self.page = 0
        self.message = ""

    @property
    def trial(self) -> dict:
        return self.trials[self.i]

    def elapsed(self) -> float:
        return time.time() - self.phase_start

    def _write(self, event: str, **fields) -> None:
        self.log.write(event, participant=self.participant, **fields)

    def _trial_write(self, event: str, **fields) -> None:
        self._write(event, trial=self.trial["trial"], condition=self.trial["condition"],
                    practice=self.trial["practice"], seconds=round(self.elapsed(), 2), **fields)

    # ---- session -----------------------------------------------------------------------------

    def start(self, participant: str, consent: bool) -> str | None:
        """Begin or resume a participant. Returns an error message, or None."""
        participant = participant.strip().upper()
        if not re.fullmatch(r"P\d{2,3}", participant):
            return "Use a participant id like P01."
        if not consent:
            return "Tick the consent box first."
        self.reset()
        self.participant, self.log = participant, Log(self.logs / f"{participant}.jsonl")
        self.trials = plan_trials(participant, self.targets)
        events = self.log.read()
        if any(e["event"] == "survey" for e in events):
            self.reset()
            return f"{participant} has already finished. Use a new participant id."
        started = {e["trial"] for e in events if e["event"] == "trial_start"}
        self.i = next((t["trial"] for t in self.trials if t["trial"] not in started), len(self.trials))
        self._write("session_start", model=self.engine.model_id, device=self.engine.device.type,
                    gallery=len(self.photos), resumed_at=self.i, plan=self.trials)
        self.phase = "intro" if self.i < len(self.trials) else "survey"
        return None

    def begin_trial(self) -> None:
        self.phase, self.phase_start = "memorise", time.time()
        self.shown, self.selected, self.queries, self.page, self.message = [], None, 0, 0, ""
        self._trial_write("trial_start", target=self.trial["target"])

    def tick(self) -> bool:
        """Advance timed phases. Returns True when the phase changed."""
        if self.phase == "memorise" and self.elapsed() >= MEMORISE:
            self.phase, self.phase_start = "distract", time.time()
            return True
        if self.phase == "distract" and self.elapsed() >= DISTRACT:
            self.phase, self.phase_start = "task", time.time()
            self._trial_write("task_start")
            if self.trial["condition"] == "browse":
                self.show_page(0)
            return True
        if self.phase == "task" and self.elapsed() >= LIMIT:
            self.end_trial(False, "time")
            return True
        return False

    def end_trial(self, found: bool, reason: str) -> None:
        self._trial_write("trial_end", target=self.trial["target"], found=found, reason=reason,
                          queries=self.queries, pages=self.page + 1)
        if self.trial["practice"]:
            self.message = ("Found it. " if found else "Not found this time. ") + \
                           "That was the practice round; the scored rounds start now."
        else:
            self.message = "Found it!" if found else ("Time is up." if reason == "time" else "Moving on.")
        self.phase = "between"

    def next_trial(self) -> None:
        self.i += 1
        if self.i < len(self.trials):
            self.begin_trial()
        else:
            self.phase = "survey"

    # ---- task actions ------------------------------------------------------------------------

    def _target_path(self) -> Path:
        return self.index.folder / self.trial["target"]

    def search(self, query: str) -> str | None:
        query = query.strip()
        if not query:
            return "Type a description first."
        if self.queries >= MAX_QUERIES:
            return "No descriptions left; browse the results or give up."
        self.queries += 1
        vector = self.engine.encode_text(query)
        hits = self.index.search(vector, SHOWN)
        self.shown, self.selected = [p.name for p, _ in hits], None
        self._trial_write("query", n=self.queries, text=query, rank=self.index.rank(vector, self._target_path()),
                          shown=SHOWN)
        return None

    def similar(self) -> str | None:
        if not self.selected:
            return "Click a photo first."
        vector = self.index.vector(self.index.folder / self.selected)
        hits = self.index.search(vector, SHOWN)
        self._trial_write("similar", source=self.selected, rank=self.index.rank(vector, self._target_path()))
        self.shown, self.selected = [p.name for p, _ in hits], None
        return None

    def show_page(self, page: int) -> None:
        last = (len(self.photos) - 1) // PAGE
        self.page = min(max(page, 0), last)
        self.shown, self.selected = self.photos[self.page * PAGE:(self.page + 1) * PAGE], None
        self._trial_write("page", page=self.page)

    def pick(self) -> str | None:
        if not self.selected:
            return "Click a photo first, then press This is my photo."
        correct = self.selected == self.trial["target"]
        self._trial_write("pick", file=self.selected, correct=correct)
        if correct:
            self.end_trial(True, "found")
            return None
        return "That is not the one. Keep looking, or give up."

    def give_up(self) -> None:
        self.end_trial(False, "gave up")

    def survey(self, answers: dict) -> str | None:
        missing = [k for k, v in answers.items() if k != "comments" and not v]
        if missing:
            return f"Please answer every question ({len(missing)} left)."
        self._write("survey", **answers)
        self.phase = "done"
        return None


def countdown(seconds: float) -> str:
    s = max(0, int(seconds + 0.999))
    return f"{s // 60}:{s % 60:02d}"


def build_ui(study: Study) -> gr.Blocks:
    blocks = {"title": "FindYourPhoto study"}
    if _accepts(gr.Blocks.__init__, "css"):  # Gradio 5; Gradio 6 takes css in launch()
        blocks.update(css=CSS, theme=gr.themes.Monochrome(primary_hue="stone"))
    with gr.Blocks(**blocks) as demo:
        header = gr.Markdown("## FindYourPhoto study")
        clock = gr.HTML()
        notice = gr.HTML()

        with gr.Column(visible=True) as setup_col:
            gr.Markdown("**For the experimenter.** Enter the participant id (P01, P02, …) and confirm consent. "
                        "Odd numbers browse first, even numbers search first.")
            with gr.Row(equal_height=True):
                pid = gr.Textbox(label="Participant id", placeholder="P01", scale=1)
                consent = gr.Checkbox(label="The participant has read the information sheet and agreed to take part",
                                      scale=3)
            start_btn = gr.Button("Start session", variant="primary")
        with gr.Column(visible=False) as intro_col:
            gr.Markdown(INSTRUCTIONS)
            begin_btn = gr.Button("Start the practice round", variant="primary")
        with gr.Column(visible=False) as memorise_col:
            no_buttons = {"buttons": []} if _accepts(gr.Image.__init__, "buttons") else \
                {"show_download_button": False, "show_share_button": False, "show_fullscreen_button": False}
            target_img = gr.Image(show_label=False, interactive=False, height=460, **no_buttons)
        with gr.Column(visible=False) as distract_col:
            distract_md = gr.Markdown()
        with gr.Column(visible=False) as task_col:
            with gr.Row(equal_height=True, visible=False) as search_row:
                query = gr.Textbox(label="Describe the photo", placeholder="e.g. a man in a red jacket on a bridge",
                                   scale=5)
                search_btn = gr.Button("Search", variant="primary", scale=1)
            with gr.Row(equal_height=True, visible=False) as browse_row:
                prev_btn = gr.Button("← Previous page")
                page_md = gr.Markdown()
                next_btn = gr.Button("Next page →")
            photos = gr.Gallery(columns=8, height="auto", allow_preview=False, show_label=False)
            with gr.Row():
                pick_btn = gr.Button("This is my photo", variant="primary")
                similar_btn = gr.Button("Find similar to selected", visible=False)
                give_up_btn = gr.Button("Give up", variant="stop")
        with gr.Column(visible=False) as between_col:
            between_md = gr.Markdown()
            next_trial_btn = gr.Button("Next round", variant="primary")
        with gr.Column(visible=False) as survey_col:
            gr.Markdown("### Last step: a short questionnaire\nFor each statement, 1 = strongly disagree, "
                        "5 = strongly agree. Answer about the **search** tool.")
            sus = [gr.Radio(SCALE, label=f"{i}. {text}") for i, text in enumerate(SUS, 1)]
            likert = {k: gr.Radio(SCALE, label=text) for k, text in LIKERT.items()}
            easier = gr.Radio(EASIER, label="Which was easier for finding the photo?")
            collection = gr.Radio(COLLECTION, label="Roughly how many photos do you keep (phone, computer, cloud)?")
            comments = gr.Textbox(label="Anything else? What worked, what did not, what you would want (optional)",
                                  lines=3)
            submit_btn = gr.Button("Submit answers", variant="primary")
        with gr.Column(visible=False) as done_col:
            gr.Markdown("## Thank you!\nThat is everything. Please call the experimenter.")
            new_btn = gr.Button("New participant (experimenter)")

        columns = {"setup": setup_col, "intro": intro_col, "memorise": memorise_col, "distract": distract_col,
                   "task": task_col, "between": between_col, "survey": survey_col, "done": done_col}

        def round_title() -> str:
            t = study.trial
            name = "Practice round" if t["practice"] else f"Round {t['trial']} of {len(study.trials) - 1}"
            how = "search" if t["condition"] == "search" else "browse"
            return f"## {name} · {how}"

        def clock_html() -> str:
            if study.phase == "memorise":
                return card(f"Remember this photo · {countdown(MEMORISE - study.elapsed())}",
                            fraction=study.elapsed() / MEMORISE)
            if study.phase == "distract":
                return card(f"Count out loud · {countdown(DISTRACT - study.elapsed())}",
                            fraction=study.elapsed() / DISTRACT)
            if study.phase == "task":
                left = LIMIT - study.elapsed()
                extra = (f" · {MAX_QUERIES - study.queries} of {MAX_QUERIES} descriptions left"
                         if study.trial["condition"] == "search" else "")
                return card(f"{countdown(left)} left{extra}", fraction=study.elapsed() / LIMIT,
                            tone="warn" if left < 30 else "info")
            return ""

        def photo_items() -> list:
            return [(thumbnail(study.index.folder / name, 240), None) for name in study.shown]

        def view(content: bool = True) -> dict:
            """Everything that depends on the phase; `content` also refreshes images (slower)."""
            out = {col: gr.update(visible=study.phase == name) for name, col in columns.items()}
            in_trial = study.phase in ("memorise", "distract", "task", "between")
            out[header] = round_title() if in_trial else "## FindYourPhoto study"
            out[clock] = clock_html()
            if not content:
                return out
            out[notice] = ""
            if study.phase == "memorise":
                out[target_img] = str(study.index.folder / study.trial["target"])
            else:
                out[target_img] = None  # never left in the page once hidden
            if study.phase == "distract":
                out[distract_md] = (f"## Count backwards out loud\n# {study.trial['countdown_from']}, "
                                    f"{study.trial['countdown_from'] - 7}, …\nin steps of 7, until the timer ends.")
            if study.phase == "task":
                searching = study.trial["condition"] == "search"
                out[search_row] = gr.update(visible=searching)
                out[similar_btn] = gr.update(visible=searching)
                out[browse_row] = gr.update(visible=not searching)
                out[query] = gr.update(value="", interactive=study.queries < MAX_QUERIES)
                out[photos] = photo_items()
                pages = (len(study.photos) - 1) // PAGE + 1
                out[page_md] = f"<center>Page {study.page + 1} of {pages}</center>"
            if study.phase == "between":
                out[between_md] = f"## {study.message}"
            return out

        def message(text: str | None, tone: str = "warn") -> dict:
            return {notice: card(html.escape(text), tone=tone) if text else ""}

        def on_start(participant, agreed):
            with study.lock:
                error = study.start(participant, agreed)
            return {**view(), **message(error, "error")}

        def on_begin():
            with study.lock:
                study.begin_trial()
            return view()

        def on_tick():
            with study.lock:
                changed = study.tick()
            return view(content=changed)

        def on_search(text):
            with study.lock:
                if study.phase != "task":
                    return {}
                error = study.search(text)
                if error:
                    return message(error)
                return {photos: photo_items(), clock: clock_html(), notice: "",
                        query: gr.update(interactive=study.queries < MAX_QUERIES)}

        def on_similar():
            with study.lock:
                error = study.similar() if study.phase == "task" else "Not now."
            return message(error) if error else {photos: photo_items(), notice: ""}

        def on_page(step: int):
            with study.lock:
                if study.phase != "task":
                    return {}
                study.show_page(study.page + step)
            pages = (len(study.photos) - 1) // PAGE + 1
            return {photos: photo_items(), page_md: f"<center>Page {study.page + 1} of {pages}</center>", notice: ""}

        def on_select(evt: gr.SelectData):
            with study.lock:
                if study.phase != "task" or evt.index >= len(study.shown):
                    return {}
                study.selected = study.shown[evt.index]
            return {notice: card(f"Photo {evt.index + 1} selected",
                                 "Press <b>This is my photo</b> if it is the one, or keep looking.")}

        def on_pick():
            with study.lock:
                if study.phase != "task":
                    return {}
                error = study.pick()
            return message(error) if error else view()

        def on_give_up():
            with study.lock:
                if study.phase == "task":
                    study.give_up()
            return view()

        def on_next():
            with study.lock:
                study.next_trial()
            return view()

        def on_submit(*values):
            names = [f"sus{i}" for i in range(1, len(SUS) + 1)] + list(LIKERT) + ["easier", "collection", "comments"]
            with study.lock:
                error = study.survey(dict(zip(names, values)))
            return {**view(), **message(error)}

        questions = sus + list(likert.values()) + [easier, collection, comments]

        def on_new():
            with study.lock:
                study.reset()
            return {**view(), pid: "", consent: False, **{q: None for q in questions}}

        everything = list(columns.values()) + [header, clock, notice, target_img, distract_md, search_row,
                                               browse_row, similar_btn, query, photos, page_md, between_md]
        timer = gr.Timer(0.5)
        timer.tick(on_tick, None, everything, show_progress="hidden")
        start_btn.click(on_start, [pid, consent], everything)
        begin_btn.click(on_begin, None, everything)
        query.submit(on_search, query, [photos, clock, notice, query])
        search_btn.click(on_search, query, [photos, clock, notice, query])
        similar_btn.click(on_similar, None, [photos, notice])
        prev_btn.click(lambda: on_page(-1), None, [photos, page_md, notice])
        next_btn.click(lambda: on_page(1), None, [photos, page_md, notice])
        photos.select(on_select, None, notice)
        pick_btn.click(on_pick, None, everything)
        give_up_btn.click(on_give_up, None, everything)
        next_trial_btn.click(on_next, None, everything)
        submit_btn.click(on_submit, questions, everything)
        new_btn.click(on_new, None, everything + [pid, consent] + questions)
    return demo


def study_targets(key_csv: Path, gallery: Path) -> list[str]:
    """Gallery files that are Flickr30k test images (the only possible targets, plan §12.1)."""
    if not key_csv.exists():
        raise SystemExit(f"{key_csv} not found. Download study_gallery_key.csv from "
                         "MyDrive/FindYourPhoto/data/meta/ into this folder, or pass its location with --key.")
    with open(key_csv) as f:
        files = [row["file"] for row in csv.DictReader(f) if row["image_id"].startswith("f_")]
    missing = [name for name in files if not (gallery / name).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} target files from {key_csv} are not in {gallery}, e.g. {missing[0]}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="FindYourPhoto user study")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--model", default="accurate", help="folder name of the model to test")
    parser.add_argument("--gallery", type=Path, default=Path("study_gallery"))
    parser.add_argument("--key", type=Path, default=Path("study_gallery_key.csv"),
                        help="file name → image id map from notebook 01 (keep it away from participants)")
    parser.add_argument("--logs", type=Path, default=Path("study_logs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()

    folders = {path.name: path for path in available_models(args.models).values()}
    if args.model not in folders:
        raise SystemExit(f"No model folder '{args.model}' in {args.models}; found {sorted(folders)}")
    engine = Engine(folders[args.model], args.device)
    index = PhotoIndex(args.gallery, engine.model_id)
    stats = index.update(engine, progress=lambda f, msg: print(f"\r{msg}", end="", flush=True))
    print(f"\n{stats['total']:,} photos ready ({stats['indexed']} newly indexed), model {engine.model_id} "
          f"on {engine.device.type}")
    targets = study_targets(args.key, args.gallery)
    print(f"{len(targets):,} possible targets; logs go to {args.logs.resolve()}")
    launch(build_ui(Study(engine, index, targets, args.logs)), server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
