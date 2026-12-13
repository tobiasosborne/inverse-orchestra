"""Perform the new score with three ensembles and three interchangeable recording chains."""

import argparse
import base64
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from experiments.provenance import file_sha256
from experiments.visiting import Profile, perform, players
from experiments.visiting.model import RATE
from experiments.visiting.play import group
from scripts.visiting_piece import SEATS, TITLE, arrangement, compose
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Score

TAKES = ("amsterdam", "neutral", "dupage")
FOLDER = Path("outputs/visiting/lantern")
BANKS = (
    "runs/colours/bank/pitched.npz",
    "runs/colours/bank/drums.npz",
    "runs/cantabile/bank/voice.npz",
)
FITTED = Path("runs/visiting/profiles")
TEMPLATE = Path("experiments/visiting/listen.html")


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)


def profile(folder, take):
    return Profile.load(folder / take / "profile.json")


def load(folder):
    score = Score.load(folder / "score.json")
    book = json.loads((folder / "session.json").read_text())
    for path in BANKS:
        if file_sha256(path) != book["banks"][path]:
            raise ValueError(f"Different synthesis bank at {path}")
    return score, book


def dry_take(score, book, settings):
    return players(score, settings, 0, book["duration"], **arrangement(score, book))


def scene(raw, settings):
    """Split after generation and send both through the same linear studio."""
    other = raw.copy()
    other[4] = 0.0
    single = np.zeros_like(raw)
    single[4] = raw[4]
    voice = perform(single, settings)
    accompaniment = perform(other, settings)
    target = perform(raw, settings)
    mismatch = float(np.max(abs(target - voice - accompaniment)))
    if mismatch > 1e-5:
        raise ValueError("The two stems cannot reproduce the mix")
    return voice, accompaniment, mismatch


def rms(x):
    return float(np.mean(x.astype(float) ** 2) ** 0.5)


def prepare(job):
    folder, take, cache = job
    score, book = load(folder)
    settings = profile(folder, take)
    direct = dry_take(score, book, settings)
    results = {}
    for studio in TAKES:
        control = replace(profile(folder, studio), ensemble=settings.ensemble)
        voice, band, error = scene(direct, control)
        mix = voice + band
        level = rms(mix)
        mono = rms(mix.mean(1))
        if min(level, mono) < 1e-6:
            raise ValueError("Empty performance")
        margin = float(np.max(abs(voice) + abs(band)))
        identifier = take + "-" + studio
        results[identifier] = {"rms": level, "mono": mono, "margin": margin, "linearity": error}
        np.savez(cache / (identifier + ".npz"), solo=voice, orchestra=band)
    return results


def audio_files(folder, voice, band, gain):
    tracks = {"solo": voice * gain, "orchestra": band * gain, "ensemble": (voice + band) * gain}
    decoded = {}
    hashes = {}
    for name, y in tracks.items():
        path = folder / (name + ".wav")
        if not np.isfinite(y).all() or abs(y).max() >= 1:
            raise ValueError(f"Invalid signal {name}")
        with sf.SoundFile(path, mode="x", samplerate=RATE, channels=2, subtype="PCM_24") as f:
            f.write(y)
        decoded[name], sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != RATE or decoded[name].shape != y.shape:
            raise ValueError("Changed WAV duration")
        hashes[name] = file_sha256(path)
    mix = decoded["ensemble"]
    if np.max(abs(mix - decoded["solo"] - decoded["orchestra"])) > 6.0e-7:
        raise ValueError("WAV stems disagree")
    return {
        "rms": rms(mix),
        "peak": float(abs(mix).max()),
        "samples": len(mix),
        "gain": gain,
        "sha256": hashes,
    }


def encode(y):
    f = BytesIO()
    sf.write(f, y, RATE, format="FLAC", subtype="PCM_16")
    data = f.getvalue()
    x, sr = sf.read(BytesIO(data), dtype="float32", always_2d=True)
    if sr != RATE or x.shape != y.shape or np.max(abs(y - x)) > 1.6e-5:
        raise ValueError("Lossy embedding")
    return base64.b64encode(data).decode("ascii")


def replay(folder, take, out):
    score, book = load(folder)
    cfg = profile(folder, take)
    recorded = json.loads((folder / take / "level.json").read_text())
    stems = dry_take(score, book, cfg)
    voice, band, _ = scene(stems, cfg)
    out.mkdir(parents=True)
    result = audio_files(out, voice, band, recorded["gain"])
    if result["sha256"] != recorded["sha256"]:
        raise ValueError("Replay changed")
    print("Exact replay", take, result["sha256"])


def grid(score, book):
    names = {c.code: k for k, c in SEATS.items()}
    notes = []
    for _, a in score.rows():
        index = 6 if a.part == 7 else group(a.part)
        notes.append(
            [index, round(a.start, 5), round(a.end, 5), a.pitch, names[a.chair.code], a.velocity]
        )
    return {
        "bars": [round(float(score.time(b.start)), 6) for b in score.bars],
        "notes": notes,
        "duration": book["duration"],
        "sr": RATE,
    }


def concert(out, fits, workers):
    out.mkdir(parents=True)
    score, book = compose()
    book["banks"] = {path: file_sha256(path) for path in BANKS}
    save(out / "session.json", book)
    score.save(out / "score.json")
    score, book = load(out)
    xml = audit_musicxml(score, write_musicxml(score, out / "concert.musicxml", title=TITLE))
    midi = audit_midi(score, write_midi(score, out / "score.mid"))
    data = grid(score, book)
    data["profiles"] = {}
    for take in TAKES:
        folder = out / take
        folder.mkdir()
        controls = Profile() if take == "neutral" else Profile.load(fits / (take + "-full.json"))
        controls.save(folder / "profile.json")
        data["profiles"][take] = controls.values()
    data["scenes"] = {}
    manifest = {}
    with TemporaryDirectory(dir=out) as name:
        cache = Path(name)
        with ProcessPoolExecutor(workers) as pool:
            jobs = [(out, take, cache) for take in TAKES]
            for result in pool.map(prepare, jobs):
                manifest.update(result)
        # One target for all combinations, including solo/mute and mono headroom.
        loudness = min(
            0.074, 0.86 / max(r["margin"] / min(r["rms"], r["mono"]) for r in manifest.values())
        )
        for key, entry in manifest.items():
            first, second = key.split("-")
            gain = float(loudness / entry["rms"])
            with np.load(cache / (key + ".npz"), allow_pickle=False) as archive:
                voice, band = archive["solo"], archive["orchestra"]
            data["scenes"][key] = {
                "mono": entry["rms"] / entry["mono"],
                "solo": encode(voice * gain),
                "orchestra": encode(band * gain),
            }
            if first == second:
                receipt = audio_files(out / first, voice, band, gain)
                save(out / first / "level.json", receipt)
                print(first, receipt, flush=True)
    page = TEMPLATE.read_text()
    (out / "listen.html").write_text(
        page.replace("@@DATA@@", json.dumps(data, separators=(",", ":"), allow_nan=False))
    )
    receipt = {
        "musicxml": xml,
        "midi": midi,
        "target_rms": loudness,
        "scenes": manifest,
        "sha256": {str(p.relative_to(out)): file_sha256(p) for p in out.rglob("*") if p.is_file()},
    }
    save(out / "receipt.json", receipt)
    print("Concert", file_sha256(out / "receipt.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profiles", type=Path, default=FITTED)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--take", choices=TAKES, default="amsterdam")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    a = parser.parse_args()
    if a.replay:
        replay(a.replay, a.take, a.out or a.replay / ("repeat-" + a.take))
    else:
        concert(a.out or FOLDER, a.profiles, a.workers)


if __name__ == "__main__":
    main()
