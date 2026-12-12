"""Offline listening comparison for the re-engraved excerpts."""

import base64
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mido
import numpy as np
import soundfile as sf
import soxr

from .listening import SR, synth
from .strings_round import BASE, SPEC, inputs


def player_midi(src, dest, info):
    """Borrow time from the previous note for a short grace figure."""
    mid = mido.MidiFile(src)
    for track in mid.tracks[1:]:
        graces = [v for v in info["graces"] if v["part"] == track.name]
        events = []
        tick = 0
        for e in track:
            tick += e.time
            events.append((tick, e))
        for t in sorted({v["tick"] for v in graces}):
            ornaments = [v for v in graces if v["tick"] == t]
            end = int(t * mid.ticks_per_beat / 12)
            tone = next(m for tick, m in events if tick == end and m.type == "note_on")
            for j, (at, m) in enumerate(events):
                if at == end and m.type == "note_off":
                    events[j] = (at - len(ornaments) * 36, m)
            for i, g in enumerate(ornaments):
                ti = end - 36 * (len(ornaments) - i)
                events.append(
                    (
                        ti,
                        mido.Message(
                            "note_on",
                            channel=tone.channel,
                            note=g["pitch"],
                            velocity=max(25, tone.velocity - 10),
                        ),
                    )
                )
                events.append(
                    (ti + 35, mido.Message("note_off", channel=tone.channel, note=g["pitch"]))
                )
        track.clear()
        last = 0
        for at, msg in sorted(events, key=lambda e: e[0]):
            track.append(msg.copy(time=at - last))
            last = at
    mid.save(dest)


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def clip(x):
    rms = max(1e-8, float(np.std(x)))
    x = x * min(0.085 / rms, 0.93 / max(abs(x).max(), 1e-7))
    with TemporaryDirectory() as tmp:
        f = Path(tmp) / "cut.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(SR),
                "-ac",
                "1",
                "-i",
                "-",
                "-b:a",
                "80k",
                str(f),
            ],
            check=True,
            input=x.astype("<f4").tobytes(),
        )
        return encoded(f.read_bytes())


def build():
    items = []
    for item, title in zip(
        SPEC["clips"],
        ["Mozart · First recording", "Mozart · Second recording", "Beethoven · New work"],
    ):
        folder = BASE / "revised" / item["role"] / "roster"
        data = json.loads((folder / "Decisions.json").read_text())
        y, sr = sf.read(inputs(item), dtype="float32")
        x = soxr.resample(y, sr, SR)
        midi = folder / "Audition.mid"
        player_midi(folder / "Playback.mid", midi, data)
        score = synth(midi, int(len(x) / SR) + 3)
        score = np.pad(score, (round(SR * data["quarter_times"][0]), 0))[: len(x)]
        if np.std(score) < 1e-4:
            raise ValueError("Silent MIDI render")
        sf.write(folder / "Audio" / "Written-score.flac", score, SR, subtype="PCM_24")
        audio = [clip(x), clip(score)]
        for label in ["Reconstruction", *data["parts"], "Residual"]:
            a, hz = sf.read(folder / "Audio" / (label.replace(" ", "-") + ".flac"))
            audio.append(clip(soxr.resample(a, hz, SR)))
        pages = []
        for path in [folder / "Concert-score.pdf", *sorted((folder / "Parts").glob("*.pdf"))]:
            with TemporaryDirectory() as tmp:
                f = Path(tmp) / "page"
                subprocess.run(
                    ["pdftoppm", "-scale-to", "1540", "-singlefile", "-png", str(path), str(f)],
                    check=True,
                )
                pages.append(encoded(f.with_suffix(".png").read_bytes()))
        bars = np.interp(
            np.asarray(data["measure_boundaries_ticks"][:-1]) / 12,
            np.arange(len(data["quarter_times"])),
            data["quarter_times"],
        )
        items.append(
            {
                "title": title,
                "id": item["id"],
                "bars": bars.tolist(),
                "audio": audio,
                "pages": pages,
            }
        )
    template = Path("scripts/strings_listen.html").read_text()
    (BASE / "Listen.html").write_text(
        template.replace("/*DATA*/", json.dumps(items, separators=(",", ":")))
    )


if __name__ == "__main__":
    build()
