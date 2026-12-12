"""Build a self-contained, sample-synchronous comparison of five openings."""

import base64
import json
import subprocess
from pathlib import Path

import fluidsynth
import mido
import numpy as np
import soundfile as sf
import soxr

SR = 24000
SECONDS = 45
OUT = Path("outputs")


def synth(mid, seconds):
    fs = fluidsynth.Synth(gain=0.32, samplerate=float(SR), channels=32)
    sfid = fs.sfload("/usr/share/sounds/sf2/TimGM6mb.sf2")
    if sfid < 0:
        raise ValueError("Install the TimGM6mb SoundFont")
    samples = np.zeros((seconds * SR, 2), np.float32)
    pos = 0
    elapsed = 0.0
    file = mido.MidiFile(mid)
    # Map each track to a separate FluidSynth channel, including the second
    # port of a large orchestra. Mido's merged iterator discards track IDs.
    messages = []
    for i, track in enumerate(file.tracks):
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type in ("note_on", "note_off", "program_change", "set_tempo"):
                messages.append((tick, i, msg))
    tempo = 500000
    previous = 0
    for tick, i, e in sorted(messages, key=lambda row: row[0]):
        elapsed += mido.tick2second(tick - previous, file.ticks_per_beat, tempo)
        previous = tick
        if e.type == "set_tempo":
            tempo = e.tempo
            continue
        ch = i - 1 + int(i > 9) if e.channel != 9 else 9
        end = min(len(samples), round(elapsed * SR))
        if end > pos:
            samples[pos:end] = fs.get_samples(end - pos).reshape(-1, 2)
            pos = end
        if pos == len(samples):
            break
        if e.type == "program_change":
            fs.program_select(ch, sfid, 128 if e.channel == 9 else 0, e.program)
        elif e.type == "note_on" and e.velocity:
            fs.noteon(ch, e.note, e.velocity)
        elif e.type in ("note_off", "note_on"):
            fs.noteoff(ch, e.note)
    fs.delete()
    return samples.mean(axis=1) / 32768


def encode(data):
    result = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(SR),
            "-ac",
            "2",
            "-i",
            "-",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "128k",
            "-joint_stereo",
            "0",
            "-f",
            "mp3",
            "-",
        ],
        input=data.astype("float32").tobytes(),
        capture_output=True,
        check=True,
    )
    return base64.b64encode(result.stdout).decode()


def build(i):
    folder = OUT / str(i)
    p = Path(f"data/mahler/{i}.mp3")
    wave, sr = sf.read(p, frames=sf.info(p).samplerate * SECONDS, always_2d=True, dtype="float32")
    a = soxr.resample(wave.mean(axis=1), sr, SR)[: SR * SECONDS]
    b = synth(folder / "score.mid", SECONDS)
    pair = np.column_stack([a, b])
    level = np.sqrt(np.mean(pair**2, axis=0))
    assert np.min(level) > 1e-5
    pair = pair / level
    pair /= abs(pair).max() * 1.04
    pair[-SR // 3 :] *= np.linspace(1.0, 0.0, SR // 3)[:, None]
    image = subprocess.check_output(
        ["pdftoppm", "-scale-to", "2050", "-png", "-singlefile", folder / "score.pdf"]
    )
    return {
        "audio": encode(pair),
        "image": base64.b64encode(image).decode(),
        "name": json.loads((folder / "summary.json").read_text())["subtitle"],
    }


def main():
    clips = [build(i) for i in range(1, 6)]
    html = Path("scripts/player.html").read_text().replace("/*CLIPS*/", json.dumps(clips))
    (OUT / "listen.html").write_text(html)


if __name__ == "__main__":
    main()
