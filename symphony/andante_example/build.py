"""Publish a self-contained HTML audition from the two released Amsterdam drafts."""

import base64
import json
import os
from dataclasses import asdict
from hashlib import sha256 as digest
from html import escape
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from symphony.score import PPQ, Score

from .example import (
    EXCERPT_STARTS,
    GRADES,
    RATE,
    READINGS,
    SOURCE,
    SPAN,
    Selection,
    align_scores,
    bass_audition,
    bass_notes,
    choose_window,
    encode_wav,
    level_match,
    note_summary,
    read_window,
    readback_and_pdf,
    sha256,
)

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).parent
OUTPUT = Path("outputs/andante-example/index.html")
MARKER = "<!-- Inverse Orchestra private Andante example -->"


def timestamp(seconds: float) -> str:
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)}:{remainder:06.3f}"


def assemble(scores: tuple[Score, Score], selection: Selection, sources: dict[str, Path]) -> dict:
    absolute = align_scores(*scores, selection)
    cuts = tuple(value - absolute[0] for value in absolute)
    start, stop = (round(value * RATE) for value in (absolute[0], absolute[-1]))
    notes = tuple(bass_notes(score, selection.first) for score in scores)
    if not all(notes):
        raise ValueError("Both readings must contain written double-bass notes in the example")
    clips, rms = level_match({key: read_window(path, start, stop) for key, path in sources.items()})
    bass, bass_rms = level_match(
        {
            f"bass-{key}": bass_audition(row, stop - start)
            for key, row in zip(READINGS, notes, strict=True)
        }
    )
    return {
        "selection": asdict(selection),
        "time": [absolute[0], absolute[-1]],
        "duration": (stop - start) / RATE,
        "sampleRate": RATE,
        "cuts": cuts,
        "wave": {key: encode_wav(audio) for key, audio in (clips | bass).items()},
        "rms": rms,
        "bassRms": bass_rms,
        "notes": [[asdict(note) for note in row] for row in notes],
        "summaries": [note_summary(row) for row in notes],
        "pulse": [
            [note.phase for note in row if note.bar == selection.first and note.phase < PPQ / 2]
            for row in notes
        ],
        "ppq": PPQ,
    }


def render(payload: dict, pdfs: tuple[str, str]) -> str:
    template = Template((ASSETS / "desk.html").read_text(encoding="utf-8"))
    style = (ASSETS / "desk.css").read_text(encoding="utf-8")
    player = (ASSETS / "desk.js").read_text(encoding="utf-8")
    selection = payload["selection"]
    first = selection["first"]
    winners = selection["ties"]
    if len(winners) == 1:
        tie_text = "It was the unique highest-gain window."
    else:
        ties = ", ".join(str(bar) for bar in winners)
        tie_text = f"Starting bars {ties} tied for first. The earliest window is shown."
    summaries = payload["summaries"]
    old_pulse, new_pulse = (" · ".join(map(str, phases)) for phases in payload["pulse"])
    pulse = (
        f"The first eighth-note pulse in bar {first} spans {PPQ // 2} ticks. "
        f"Its attacks fall at ticks {old_pulse} before revision and {new_pulse} after."
        if old_pulse and new_pulse
        else ""
    )
    return template.substitute(
        marker=MARKER,
        style=style,
        player=player,
        style_hash=base64.b64encode(digest(style.encode()).digest()).decode(),
        player_hash=base64.b64encode(digest(player.encode()).digest()).decode(),
        payload=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
        first=first,
        last=first + SPAN - 1,
        start=timestamp(payload["time"][0]),
        stop=timestamp(payload["time"][1]),
        duration=f"{payload['duration']:.2f}",
        original=selection["original"],
        revised=selection["revised"],
        windows=selection["windows"],
        tie_text=tie_text,
        old_pitch=escape(summaries[0]["pitch"]),
        new_pitch=escape(summaries[1]["pitch"]),
        old_attacks=summaries[0]["attacks"],
        new_attacks=summaries[1]["attacks"],
        old_ticks=summaries[0]["ticks"],
        new_ticks=summaries[1]["ticks"],
        old_common=summaries[0]["common"],
        new_common=summaries[1]["common"],
        pulse=escape(pulse),
        old_pdf=escape(pdfs[0]),
        new_pdf=escape(pdfs[1]),
    )


def build(root: Path = ROOT, destination: Path | None = None) -> Path:
    root = root.resolve()
    target = destination or OUTPUT
    if not target.is_absolute():
        target = root / target
    if target.is_symlink() or target.suffix != ".html":
        raise ValueError("Expected a direct HTML destination")
    target = target.resolve()
    if target.exists():
        with target.open(encoding="utf-8") as file:
            if MARKER not in file.read(512):
                raise ValueError(f"Existing file is outside the Andante example: {target}")

    grades = json.loads((root / GRADES).read_bytes())["readings"]
    scores = []
    sources = {"concert": root / SOURCE}
    pdfs = []
    for label in READINGS:
        ledger = f"{EXCERPT_STARTS}/predictions/{label}/ledger.json"
        path = root / ledger
        ledger_hash = sha256(path)
        score = Score.load(path)
        if (
            len(score.bars) != grades[label]["bars"]
            or len(score.notes) != grades[label]["notes"]
            or list(score.bars[0].meter) != grades[label]["first_meter"]
        ):
            raise ValueError(f"The published grade describes a different reading: {label}")
        scores.append(score)
        sources[label], pdf = readback_and_pdf(root, label, ledger, ledger_hash)
        pdfs.append(quote(Path(os.path.relpath(pdf, target.parent)).as_posix(), safe="/"))
    selection = choose_window(
        grades["original"]["sample"]["desk"]["by_bar"],
        grades["both"]["sample"]["desk"]["by_bar"],
        len(scores[0].bars),
    )
    html = render(assemble(tuple(scores), selection, sources), tuple(pdfs))
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(html)
            file.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target
