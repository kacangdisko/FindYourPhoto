"""Embeddings of every photo in a folder, kept in one SQLite file next to the photos (plan §11.2).

<folder>/.findyourphoto/<model_id>/index.sqlite holds one row per photo: relative path, size,
modification time, a content fingerprint and the fp16 embedding. Indexing commits every batch, so it
can be stopped and resumed, and a later run only embeds new or changed files. When only the
modification time differs (copying or unzipping a folder resets it), the fingerprint decides, so a
pre-built index stays valid after the folder is moved to another computer. Search is an exact inner product over
all embeddings, which is instant for archives up to ~10^5 photos (plan §11.4).
"""

import hashlib
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .photos import INDEX_DIR, find_photos, load_photo

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS photos (
    path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, fingerprint TEXT, embedding BLOB, error TEXT
);
"""


def fingerprint(path: Path) -> str:
    """Hash of the first 64 KB: cheap, and changes when the photo is edited or replaced."""
    with open(path, "rb") as f:
        return hashlib.sha1(f.read(1 << 16)).hexdigest()


def _load(path: Path):
    """(image or None, error or None, fingerprint or None)."""
    try:
        fp = fingerprint(path)
    except OSError as e:
        return None, f"{type(e).__name__}: {e}", None
    try:
        return load_photo(path), None, fp
    except Exception as e:  # corrupt or unsupported file: recorded, not retried until it changes
        return None, f"{type(e).__name__}: {e}", fp


class PhotoIndex:
    def __init__(self, folder: Path, model_id: str):
        self.folder = Path(folder)
        self.file = self.folder / INDEX_DIR / model_id / "index.sqlite"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.file, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('model_id', ?)", (model_id,))
        stored = self.db.execute("SELECT value FROM meta WHERE key = 'model_id'").fetchone()[0]
        if stored != model_id:
            raise ValueError(f"Index was built with model {stored}, not {model_id}")
        self.db.commit()
        self._cache = None

    def _changes(self):
        """Compare the folder with the index. Yields progress events, returns
        (photos to embed, relative paths gone from disk, (new mtime, path) of photos whose timestamp alone changed)."""
        yield {"stage": "scan"}
        paths = find_photos(self.folder)
        known = {p: (s, m, f) for p, s, m, f in self.db.execute("SELECT path, size, mtime_ns, fingerprint FROM photos")}
        todo, touched, on_disk = [], [], set()
        last = 0.0
        for i, path in enumerate(paths):
            if time.time() - last > 0.25:
                last = time.time()
                yield {"stage": "check", "done": i, "total": len(paths)}
            rel = path.relative_to(self.folder).as_posix()
            on_disk.add(rel)
            st = path.stat()
            old = known.get(rel)
            if old and old[:2] == (st.st_size, st.st_mtime_ns):
                continue
            if old and old[0] == st.st_size and old[2] == fingerprint(path):
                touched.append((st.st_mtime_ns, rel))  # same content, only the timestamp changed
            else:
                todo.append(path)
        yield {"stage": "check", "done": len(paths), "total": len(paths)}
        return todo, [rel for rel in known if rel not in on_disk], touched

    def update_steps(self, engine, batch_size: int = 32, stop=lambda: False):
        """Index new and changed photos and drop deleted ones, yielding progress events as dicts.

        Stages: 'scan', 'check' (done/total), 'embed' (done/total/rate/eta plus the batch's images),
        then a final 'done' with the stats. `stop()` is checked between batches; everything embedded
        so far is already saved, so the next update continues where this one stopped.
        """
        start = time.time()
        todo, removed, touched = yield from self._changes()
        with self.lock:
            self.db.executemany("DELETE FROM photos WHERE path = ?", [(r,) for r in removed])
            self.db.executemany("UPDATE photos SET mtime_ns = ? WHERE path = ?", touched)
            self.db.commit()

        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        indexed = failed = 0
        stopped = False
        embed_start = time.time()
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = [pool.submit(_load, p) for p in batches[0]] if batches else []
            for k, batch in enumerate(batches):
                if stop():
                    stopped = True
                    for f in pending:
                        f.cancel()
                    break
                loaded = [f.result() for f in pending]
                if k + 1 < len(batches):  # decode the next batch while this one is encoded
                    pending = [pool.submit(_load, p) for p in batches[k + 1]]

                ok = [i for i, (im, _, _) in enumerate(loaded) if im is not None]
                vectors = dict(zip(ok, engine.encode_photos([loaded[i][0] for i in ok]))) if ok else {}
                rows = []
                for i, path in enumerate(batch):
                    st = path.stat()
                    emb = vectors[i].astype(np.float16).tobytes() if i in vectors else None
                    rows.append((path.relative_to(self.folder).as_posix(), st.st_size, st.st_mtime_ns,
                                 loaded[i][2], emb, loaded[i][1]))
                with self.lock:
                    self.db.executemany("INSERT OR REPLACE INTO photos VALUES (?, ?, ?, ?, ?, ?)", rows)
                    self.db.commit()
                indexed += len(ok)
                failed += len(batch) - len(ok)

                done = indexed + failed
                rate = done / max(time.time() - embed_start, 1e-6)
                yield {"stage": "embed", "done": done, "total": len(todo), "rate": rate,
                       "eta": (len(todo) - done) / rate, "images": [loaded[i][0] for i in ok]}

        self._cache = None
        yield {"stage": "done", "indexed": indexed, "failed": failed, "removed": len(removed),
               "remaining": len(todo) - indexed - failed, "stopped": stopped,
               "total": len(self), "seconds": time.time() - start}

    def update(self, engine, batch_size: int = 32, progress=None) -> dict:
        """Run `update_steps` to the end and return its stats. `progress(fraction, message)` is optional."""
        for event in self.update_steps(engine, batch_size):
            if progress and event["stage"] == "embed":
                progress(event["done"] / event["total"],
                         f"Indexed {event['done']} of {event['total']} new photos, about {event['eta'] / 60:.0f} min left")
        return event

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM photos WHERE embedding IS NOT NULL").fetchone()[0]

    def failures(self) -> list[tuple[str, str]]:
        return self.db.execute("SELECT path, error FROM photos WHERE error IS NOT NULL ORDER BY path").fetchall()

    def size_mb(self) -> float:
        return self.file.stat().st_size / 1e6

    def embeddings(self) -> tuple[list[str], np.ndarray]:
        """(relative paths, float32 matrix with one normalised row per photo); cached until the next update."""
        if self._cache is None:
            with self.lock:
                rows = self.db.execute(
                    "SELECT path, embedding FROM photos WHERE embedding IS NOT NULL ORDER BY path").fetchall()
            matrix = (np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(len(rows), -1)
                      .astype(np.float32) if rows else np.zeros((0, 0), np.float32))
            self._cache = ([r[0] for r in rows], matrix)
        return self._cache

    def search(self, vector: np.ndarray, k: int = 20) -> list[tuple[Path, float]]:
        """The k photos whose embeddings are closest to `vector` (cosine similarity)."""
        paths, matrix = self.embeddings()
        if not paths:
            return []
        scores = matrix @ vector.astype(np.float32)
        k = min(k, len(paths))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.folder / paths[i], float(scores[i])) for i in top]

    def rank(self, vector: np.ndarray, path: Path) -> int | None:
        """1-based position of `path` when all photos are sorted by similarity to `vector`."""
        paths, matrix = self.embeddings()
        rel = Path(path).relative_to(self.folder).as_posix()
        if rel not in paths:
            return None
        scores = matrix @ vector.astype(np.float32)
        return int((scores > scores[paths.index(rel)]).sum()) + 1

    def vector(self, path: Path) -> np.ndarray | None:
        """Stored embedding of one photo, for "find similar"."""
        rel = Path(path).relative_to(self.folder).as_posix()
        row = self.db.execute("SELECT embedding FROM photos WHERE path = ?", (rel,)).fetchone()
        return np.frombuffer(row[0], dtype=np.float16).astype(np.float32) if row and row[0] else None

    def close(self) -> None:
        self.db.close()
