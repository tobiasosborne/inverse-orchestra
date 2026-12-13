"""Publish the released Urlicht voice studies as a private local listening desk."""

import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from experiments.provenance import file_sha256
from symphony.engraving import score_hash, spell_concert
from symphony.score import Score
from symphony.solo import VOCAL

from .audio import SR, pack_audio, released_mix, sealed_outputs, wave_info

ARIA = Path("outputs/aria")
DESTINATION = Path("outputs/voice-desk")
_ASSETS = Path(__file__).with_name("assets")
_BUDGET = 1_000_000_000
_VOWELS = {"a", "e", "i", "o", "u"}
_DUPAGE = {
    "label": "DuPage 2004",
    "performers": "DuPage Symphony Orchestra with soloists and chorus",
    "credit": "Barbara Schubert, conductor · Eric Pancer, recording · 22 May 2004",
    "source": "https://archive.org/details/dupageso-2004-05-22",
    "sourceLabel": "Internet Archive",
}


def _read(path):
    return json.loads(path.read_bytes())


def _url(path, destination):
    relative = Path(os.path.relpath(path.resolve(strict=True), destination)).as_posix()
    return quote(relative, safe="/.")


def _spelled(pitch, bar):
    step, alter, octave = spell_concert(pitch, bar.fifths, bar.mode)
    return step + "♯" * max(0, alter) + "♭" * max(0, -alter) + str(octave)


def contours(score, colours=None):
    """Keep the original attack index through measured and written timing."""
    written = {n.attack: n for n, a in score.rows() if a.part in VOCAL}
    measured = [(i, a) for i, a in enumerate(score.attacks) if a.part in VOCAL]
    if not written or not measured:
        raise ValueError("The released ledger has no solo voice")
    if colours is not None and len(colours) != len(measured):
        raise ValueError("The vowel receipt has a different number of vocal attacks")
    heard, readback = [], []
    for j, (i, attack) in enumerate(measured):
        note = written.get(i)
        bar_index = 0 if note is None else score.locate(note.start)[0]
        item = {
            "id": i,
            "pitch": attack.pitch,
            "label": _spelled(attack.pitch, score.bars[bar_index]),
            "start": attack.start,
            "stop": attack.end,
            "written": note is not None,
        }
        if colours is not None:
            tone = colours[j]
            if (tone["start_s"], tone["end_s"], tone["pitch"]) != (
                attack.start,
                attack.end,
                attack.pitch,
            ):
                raise ValueError("Vowel controls disagree with their released measured attack")
            vowels = [tone["vowel"], tone["end_vowel"] or tone["vowel"]]
            if any(vowel not in _VOWELS for vowel in vowels):
                raise ValueError("Expected bounded vowel-colour codes")
            item["colour"] = vowels
        heard.append(item)
        if note is not None:
            readback.append(
                {
                    "id": i,
                    "pitch": item["pitch"],
                    "label": item["label"],
                    "start": float(score.time(note.start)),
                    "stop": float(score.time(note.stop)),
                    "written": True,
                }
            )
    return {
        "performance": sorted(heard, key=lambda x: (x["start"], x["id"])),
        "readback": sorted(readback, key=lambda x: (x["start"], x["id"])),
    }


def _score_links(folder, score, digest, report, dest):
    edition = folder / "edition"
    path = edition / "audit.json"
    audit = _read(path)
    if file_sha256(path) != report["edition"] or audit["score_sha256"] != digest:
        raise ValueError("Printed edition is not bound to the released vocal score")
    declared = audit["files_sha256"]
    solo = next((chair for chair in score.chairs if chair.section in VOCAL), None)
    if solo is None:
        raise ValueError("The score has no written solo part")
    names = {"conductor": "conductor.pdf", "solo": f"parts/{solo.code}.pdf"}
    if any(file_sha256(edition / name) != declared[name] for name in names.values()):
        raise ValueError("A released conductor or solo PDF changed")
    desk = folder / "desk" / "index.html"
    matched = re.search(
        r'<script id="desk-data" type="application/json">(.*?)</script>',
        desk.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    if matched is None:
        raise ValueError("The released score desk is missing its metadata")
    data = json.loads(matched.group(1))
    move = data["movements"][0]
    if (
        len(data["movements"]) != 1
        or move["scoreSha256"] != digest
        or len(move["measures"]) != len(score.bars)
    ):
        raise ValueError("The released score desk is for a different score")
    return {
        **{key: _url(edition / name, dest) for key, name in names.items()},
        "desk": _url(desk, dest),
        "deskKey": move["key"],
    }


def _take(aria, name, dest):
    issued = aria / "stage" / name
    heard = aria / "audio" / name
    original = aria / "original" / f"{name}.wav"
    score = Score.load(issued / "ledger.json")
    digest = score_hash(score)
    report = _read(issued / "report.json")
    if (
        file_sha256(issued / "ledger.json") != digest
        or report["ledger"] != digest
        or report["bars"] != len(score.bars)
        or report["written_attacks"] != len(score.notes)
    ):
        raise ValueError("The study report disagrees with the released score")

    controls = heard / "fit"
    colour_hash = colours = None
    if (controls / "controls.json").is_file():
        _, freeze = sealed_outputs(controls, ("controls.json",))
        vowels = _read(controls / "controls.json")
        if vowels["ledger_sha256"] != digest or vowels["role"] != freeze["settings"]["role"]:
            raise ValueError("The vowel-colour report is for a different study")
        colour_hash = file_sha256(controls / "controls.json")
        colours = vowels["tones"]
    notes = contours(score, colours)
    wave = wave_info(original)
    if max(item["stop"] for item in notes["performance"]) > wave.duration + 0.001:
        raise ValueError("The measured solo does not fit the released original recording window")

    om = "original"
    origins = {om: {"concert": original}}
    media = {
        om: {
            "frames": wave.frames,
            "duration": wave.duration,
            "sourceSha256": file_sha256(original),
        }
    }
    for mode in ("performance", "readback"):
        files, frames, validation, freeze = released_mix(
            heard / mode, mode, digest, len(notes[mode])
        )
        if (
            colour_hash is not None
            and mode == "performance"
            and colour_hash not in freeze["inputs"].values()
        ):
            raise ValueError("The measured render used another vowel-colour receipt")
        origins[mode] = {k: v for k, v in files.items() if k != "ensemble"}
        media[mode] = {"frames": frames, "duration": frames / SR, **validation}
    first = 0 if score.bars[0].short else 1
    bars = [bar.start for bar in score.bars] + [score.bars[-1].stop]
    result = {
        "key": name,
        "scoreSha256": digest,
        "notes": notes,
        "firstMeasure": first,
        "barTimes": list(map(float, score.time(bars))),
        "links": _score_links(issued, score, digest, report, dest),
        "media": media,
    }
    return result, origins


def write_site(destination, data):
    template = (_ASSETS / "index.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    (destination / "index.html").write_text(template.replace("%%DATA%%", payload), encoding="utf-8")
    for name in ("desk.css", "desk.js"):
        shutil.copyfile(_ASSETS / name, destination / name)


def build_urlicht(output=DESTINATION, *, aria=ARIA):
    dest = Path(output).resolve()
    aria = Path(aria).resolve(strict=True)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"Choose a new or empty destination: {dest}")
    if dest.is_relative_to(aria) or dest in aria.parents:
        raise ValueError("Place the listening desk outside the released audio archives")
    amsterdam, a = _take(aria, "amsterdam", dest)
    dupage, b = _take(aria, "dupage", dest)
    credit = _read(Path("benchmarks/urlicht-transfer.json"))
    amsterdam["credit"] = {
        "label": "Amsterdam 1951",
        "performers": "Kathleen Ferrier, contralto · Concertgebouw Orchestra",
        "credit": "Otto Klemperer, conductor · Holland Festival 1951",
        "source": credit["catalogue"],
        "sourceLabel": "Liber Liber",
        "license": "CC BY-NC-SA 4.0",
        "licenseUrl": credit["catalogue_terms"],
    }
    dupage["credit"] = _DUPAGE
    audio = [
        (take, mode, role, path)
        for take, files in ((amsterdam, a), (dupage, b))
        for mode, roles in files.items()
        for role, path in roles.items()
    ]
    # Bound even the temporary FLAC and base64 copies before any output.
    if sum(path.stat().st_size for _, _, _, path in audio) * 2.5 > _BUDGET:
        raise ValueError("The local audio copies could exceed the asset budget")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".voice-desk-", dir=dest.parent) as temp:
        stage = Path(temp)
        (stage / "audio").mkdir()
        for take, mode, role, path in audio:
            key = "-".join((take["key"], mode, role))
            asset = "audio/" + key + ".js"
            frames = pack_audio(path, stage / asset, key)
            item = take["media"][mode]
            expected = item["sourceSha256"] if mode == "original" else item["sourceSha256"][role]
            if frames != item["frames"] or file_sha256(path) != expected:
                raise ValueError("A released WAV changed while its local copy was being prepared")
            item.setdefault("assets", {})[role] = {"key": key, "url": asset}
        data = {
            "format": "inverse-orchestra/voice-desk-1",
            "sampleRate": SR,
            "takes": {"amsterdam": amsterdam, "dupage": dupage},
        }
        write_site(stage, data)
        if sum(f.stat().st_size for f in stage.rglob("*") if f.is_file()) > _BUDGET:
            raise ValueError("Generated audio exceeded the local asset budget")
        stage.replace(dest)
    return dest / "index.html"
