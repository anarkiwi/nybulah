"""Per-halftrack features of every disk image in a tree, for corpus statistics.

Files and (nested) zip members are loaded with
:func:`vagrant_moses.images.image.loads` and measured with
:func:`vagrant_moses.images.survey.measure_image`. Results
are written as columnar ``part-NNNNN.npz`` files so a scan can resume.
"""

import hashlib
import io
import json
import multiprocessing
import os
import pathlib
import time
import zipfile

import numpy as np
from tqdm import tqdm
from vagrant_moses.images.image import DiskImage, best_revolution, loads
from vagrant_moses.images.nib import write_nib
from vagrant_moses.images.survey import NIB_KINDS, TRACK_DTYPE, measure_image, spans

from .formats.image import load_captures

SUFFIXES = {".nib", ".nbz", ".nb2", ".g64", ".g71", ".p64", ".scp"}
GCR_KINDS = {"g64", "g71"}
PART_IMAGES = 256
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
NUMBA_THREADS = "NUMBA_NUM_THREADS"
IMAGE_FIELDS = ("key", "fmt", "sha1", "pair", "error")
IMAGE_INTS = ("disk_id", "cosmetic_id", "tracks")


def survey_image(image, pair=None, revolution=best_revolution):
    """Per-track feature rows (``TRACK_DTYPE``) and sync lengths of a DiskImage
    (see :func:`vagrant_moses.images.survey.measure_image`).

    ``pair`` is a G64/G71 image of the same disk to compare against;
    ``revolution(captures, key)`` returns the ``(capture, bits, cycle)`` under
    test. Returns ``(rows, sync_lengths, sync_rows, (format ID, BAM ID))``.
    """
    measured = measure_image(image, pair, revolution)
    cols = measured.spans()
    return measured.rows, cols["sync_len"], cols["sync_row"], measured.ids


def _zip_items(source, prefix):
    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            suffix = pathlib.PurePath(info.filename).suffix.lower()
            if suffix == ".zip":
                try:
                    yield from _zip_items(
                        io.BytesIO(archive.read(info)), prefix + (info.filename,)
                    )
                except (zipfile.BadZipFile, OSError, EOFError):
                    continue
            elif suffix in SUFFIXES and not info.is_dir():
                yield prefix + (info.filename,)


def list_items(root, progress=True):
    """Every image under ``root`` as a tuple: relative path, then zip members."""
    root = pathlib.Path(root)
    items = []
    for path in tqdm(
        sorted(root.rglob("*")), desc="list", unit="file", disable=not progress
    ):
        rel = str(path.relative_to(root))
        if path.suffix.lower() == ".zip":
            try:
                items += list(_zip_items(path, (rel,)))
            except (zipfile.BadZipFile, OSError, EOFError):
                continue
        elif path.suffix.lower() in SUFFIXES and path.is_file():
            items.append((rel,))
    return items


def read_item(root, item):
    """Bytes of an item from :func:`list_items`.

    Archives are read through their central directory, so only the member's
    compressed bytes are fetched, not the whole archive.
    """
    path = pathlib.Path(root) / item[0]
    if len(item) == 1:
        return path.read_bytes()
    source = path
    for member in item[1:]:
        with zipfile.ZipFile(source) as archive:
            data = archive.read(member)
        source = io.BytesIO(data)
    return data


def item_key(item):
    """Stable text key of an item."""
    return "::".join(item)


def pair_jobs(items):
    """``(item, G64 item of the same disk or None)``: NIB-family and G64 by stem."""
    groups = {}
    for item in items:
        path = pathlib.PurePath(item[-1])
        groups.setdefault((item[:-1], str(path.parent), path.stem.lower()), []).append(
            item
        )
    jobs = []
    for group in groups.values():
        g64 = [i for i in group if pathlib.PurePath(i[-1]).suffix.lower() == ".g64"]
        for item in group:
            nib = pathlib.PurePath(item[-1]).suffix.lower() in {".nib", ".nbz", ".nb2"}
            jobs.append((item, g64[0] if nib and g64 else None))
    return jobs


def _fingerprint(image, buf):
    data = write_nib(image.source) if image.kind in NIB_KINDS else buf
    return hashlib.sha1(data).hexdigest()


def run_job(root, item, pair=None):
    """Survey one item: ``(image record, rows, span columns)`` (see :func:`spans`)."""
    start = time.perf_counter()
    meta = dict.fromkeys(IMAGE_FIELDS, "") | dict.fromkeys(IMAGE_INTS, -1)
    meta["key"], meta["pair"] = item_key(item), item_key(pair) if pair else ""
    rows, cols = np.zeros(0, TRACK_DTYPE), spans([])
    try:
        buf = read_item(root, item)
        image = loads(buf, item[-1])
        meta["fmt"], meta["sha1"] = image.kind, _fingerprint(image, buf)
        other = loads(read_item(root, pair), pair[-1]) if pair else None
        measured = measure_image(image, other)
        rows, cols = measured.rows, measured.spans()
        meta["disk_id"], meta["cosmetic_id"] = measured.ids
        meta["tracks"] = len(rows)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        meta["error"] = f"{type(exc).__name__}: {exc}"
    meta["seconds"] = time.perf_counter() - start
    return meta, rows, cols


def _job(args):
    return run_job(*args)


def save_part(path, results):
    """Write survey results as one columnar part (atomic rename)."""
    rows = [r[1] for r in results]
    image = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    tracks = np.concatenate(rows) if rows else np.zeros(0, TRACK_DTYPE)
    tracks["image"] = image
    offsets = np.cumsum([0] + [len(r) for r in rows])[:-1]
    arrays = {
        f"image_{name}": np.array([r[0][name] for r in results])
        for name in IMAGE_FIELDS + IMAGE_INTS + ("seconds",)
    }
    arrays["tracks"] = tracks
    for name, empty in spans([]).items():
        shift = offsets if name.endswith("_row") else np.zeros(len(results), np.int64)
        arrays[name] = np.concatenate(
            [empty] + [r[2][name] + o for r, o in zip(results, shift)]
        ).astype(empty.dtype)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp, path)


def load_survey(out):
    """Concatenate every part in ``out``: image columns, tracks and span columns."""
    parts = [dict(np.load(p)) for p in sorted(pathlib.Path(out).glob("part-*.npz"))]
    if not parts:
        return {"tracks": np.zeros(0, TRACK_DTYPE)} | spans([])
    images = np.cumsum([0] + [len(p["image_key"]) for p in parts])
    rows = np.cumsum([0] + [len(p["tracks"]) for p in parts])
    out = {
        k: np.concatenate(
            [p[k] + r if k.endswith("_row") else p[k] for p, r in zip(parts, rows)]
        )
        for k in parts[0]
    }
    out["tracks"]["image"] += np.repeat(images[:-1], [len(p["tracks"]) for p in parts])
    return out


def _listing(root, out, progress):
    """Items under ``root``, listed once and cached in ``out``."""
    listing = out / "items.json"
    if listing.exists():
        return [tuple(i) for i in json.loads(listing.read_text())]
    items = list_items(root, progress)
    listing.write_text(json.dumps(items))
    return items


def _surveyed(parts):
    done = set()
    for part in parts:
        with np.load(part) as data:
            done.update(np.asarray(data["image_key"], str).tolist())
    return done


def scan(root, out, workers=18, limit=None, progress=True):
    """Survey every not yet surveyed item under ``root`` into ``out``."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = _listing(root, out, progress)
    parts = sorted(out.glob("part-*.npz"))
    done = _surveyed(parts)
    todo = [j for j in pair_jobs(items) if item_key(j[0]) not in done][:limit]
    for var in THREAD_VARS:
        os.environ.setdefault(var, "2")
    os.environ.setdefault(NUMBA_THREADS, "2")
    number = len(parts)
    batch = []
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for result in tqdm(
            pool.imap_unordered(_job, [(str(root), *j) for j in todo]),
            total=len(todo),
            desc="survey",
            unit="img",
            disable=not progress,
        ):
            batch.append(result)
            if len(batch) >= PART_IMAGES:
                save_part(out / f"part-{number:05d}.npz", batch)
                number, batch = number + 1, []
    if batch:
        save_part(out / f"part-{number:05d}.npz", batch)
    return len(todo)


def survey_captures(captures):
    """Survey captures keyed by halftrack: ``{key: [formats.image.Capture]}``."""
    return survey_image(DiskImage("capture", captures))


class Survey:
    """Survey a corpus of disk images into per-track feature tables and a summary."""

    NEEDS_ADAPTER = False

    @staticmethod
    def add_arguments(ap):
        ap.add_argument("corpus", type=pathlib.Path, nargs="?")
        ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("survey"))
        ap.add_argument("--workers", type=int, default=os.cpu_count())
        ap.add_argument("--limit", type=int, help="survey at most this many images")
        ap.add_argument(
            "--captures",
            type=pathlib.Path,
            help="nibbler capture records of a reference disk (read-*.npz)",
        )

    @staticmethod
    def execute(args, _cbm=None):
        from .scenarios import summarise

        surveyed = (
            0
            if args.corpus is None
            else scan(args.corpus, args.out, args.workers, args.limit)
        )
        reference = None
        if args.captures is not None:
            rows, lengths, _, _ = survey_captures(load_captures(args.captures))
            reference = (rows, lengths)
        summary = summarise(load_survey(args.out), reference)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
        out = {"surveyed": surveyed, "summary": str(args.out / "summary.json")}
        print(json.dumps(out))
        return out
