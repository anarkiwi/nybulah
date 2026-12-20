"""Survey disk images with an optional hardware capture as a reference."""

import json
import os
import pathlib

from vagrant_moses.images.corpus import load_survey, scan
from vagrant_moses.images.corpus_stats import summarise
from vagrant_moses.images.image import DiskImage, best_revolution
from vagrant_moses.images.survey import measure_image

from .formats.image import load_captures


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
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
        out = {"surveyed": surveyed, "summary": str(args.out / "summary.json")}
        print(json.dumps(out))
        return out
