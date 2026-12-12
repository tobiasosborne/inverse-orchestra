"""Reopen the original full research volume, player parts and synthesized performances."""

import hashlib
import json

import soundfile as sf
from pypdf import PdfReader

from symphony.engraving import audit_publication
from symphony.score import Score

from .duet_data import sha
from .symphony_editions import PANEL, ROOT, ledgers
from .symphony_perform import BANK

PRINT = "9bb03264fcbea66ab8e9ea1f687841af7feb165c0fa0d7bd139101f5b417cfb7"
PLAY = "c7c8884729da3d5de5497881d5ffbeb9e6de141f20066866c3f4700216567e79"


def pinned(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Different delivery report: {path}")
    return json.loads(raw)


def verify():
    publication = ROOT / "review"
    audio = ROOT / "readback"
    edition = pinned(publication / "edition.json", PRINT)
    playback = pinned(audio / "readback.json", PLAY)
    if edition["sources"] != sha(PANEL) or playback["panel"] != sha(PANEL):
        raise ValueError("Movement identity changed")
    volume = publication / "mahler-ii.pdf"
    if sha(volume) != edition["book"]:
        raise ValueError("Modified conductor volume")
    book = PdfReader(volume, strict=True)
    if len(book.pages) != sum(r["pages"] for r in edition["movements"]) or len(book.outline) != 5:
        raise ValueError("Incomplete conductor volume")
    bank = sha(BANK)
    for i, (path, p, r) in enumerate(
        zip(ledgers(), edition["movements"], playback["results"], strict=True), 1
    ):
        if not (sha(path) == p["ledger"] == r["ledger"]) or r["bank"] != bank:
            raise ValueError("Mismatched ledger or instrument bank")
        score = Score.load(path)
        root = publication / str(i)
        audit_publication(score, root, expected_audit_sha256=p["manifest"])
        if sha(root / "conductor.pdf") != p["conductor"] or len(score.notes) != p["attacks"]:
            raise ValueError(f"Modified movement {i}")
        dest = audio / str(i)
        if json.loads((dest / "report.json").read_text()) != r or r["mode"] != "readback":
            raise ValueError("Unexpected performance report")
        for filename, digest in r["files"].items():
            if sha(dest / filename) != digest:
                raise ValueError(f"Modified performance file {filename}")
        with sf.SoundFile(dest / "mix.wav") as wave:
            if wave.channels != 2 or wave.frames / wave.samplerate != r["seconds"]:
                raise ValueError("Unexpected stereo duration")
        print(
            f"Movement {i} verified, {len(score.notes):,} written attacks, {p['desks']} desks",
            flush=True,
        )
    print(f"Verified the original {len(book.pages)} pages and all five performances")


if __name__ == "__main__":
    verify()
