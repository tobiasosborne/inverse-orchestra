"""Score selection, independently aligned audio, and provenance for an illustration."""

import base64
import io
import json
import math
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly

from orchestra.parts import PARTS
from symphony.engraving.pitch import spell_concert
from symphony.score import Score

RATE = 24_000
SPAN = 6
READINGS = ("original", "both")
BASS = next(index for index, part in enumerate(PARTS) if part.name == "Double bass")
EXCERPT_STARTS = "outputs/andante-ink/first/amsterdam"
EDITION_PROOFS = "outputs/andante-ink/proofs/amsterdam"
SOURCE = "runs/concert/andante/performance.wav"
GRADES = "outputs/andante-ink/first/amsterdam-grade/grades.json"


@dataclass(frozen=True)
class Selection:
    first: int
    original: int
    revised: int
    ties: tuple[int, ...]
    windows: int


@dataclass(frozen=True)
class BassNote:
    start: float
    stop: float
    pitch: int
    spelling: str
    ticks: int
    bar: int
    phase: int


def choose_window(original: dict, revised: dict, bar_count: int) -> Selection:
    """Rank complete six-bar windows by added strict written desk matches."""
    old, new = (
        {int(key): row["matched"] for key, row in bars.items()} for bars in (original, revised)
    )
    candidates = []
    compared = old.keys() & new.keys()
    for start in range(1, bar_count - SPAN + 2):
        bars = range(start, start + SPAN)
        if all(bar in compared for bar in bars):
            candidates.append((start, sum(old[key] for key in bars), sum(new[key] for key in bars)))
    if not candidates:
        raise ValueError("No complete six-bar window in the shared graded bars")
    strongest = max(after - before for _, before, after in candidates)
    winners = [
        (start, before, after) for start, before, after in candidates if after - before == strongest
    ]
    first, before, after = winners[0]
    return Selection(first, before, after, tuple(item[0] for item in winners), len(candidates))


def align_scores(original: Score, revised: Score, selection: Selection) -> tuple[float, ...]:
    original_grid = [(bar.start, bar.stop, bar.numerator, bar.denominator) for bar in original.bars]
    revised_grid = [(bar.start, bar.stop, bar.numerator, bar.denominator) for bar in revised.bars]
    if original_grid != revised_grid or original.clock != revised.clock:
        raise ValueError("Readings must share the same meter, bar boundaries and score clock")
    bars = original.bars[selection.first - 1 : selection.first - 1 + SPAN]
    if len(bars) != SPAN or selection.first < 1:
        raise ValueError("Selected bars are outside the score")
    return tuple(map(float, original.time([bar.start for bar in bars] + [bars[-1].stop])))


def bass_notes(score: Score, first: int) -> tuple[BassNote, ...]:
    start_tick = score.bars[first - 1].start
    stop_tick = score.bars[first + SPAN - 2].stop
    start_seconds = float(score.time(start_tick))
    pitches = []
    accidental = {-2: "𝄫", -1: "♭", 0: "", 1: "♯", 2: "𝄪"}
    for note, attack in score.rows():
        if attack.part != BASS or note.start >= stop_tick or note.stop <= start_tick:
            continue
        bar_index, phase = score.locate(note.start)
        bar = score.bars[bar_index]
        step, alter, octave = note.spelling or spell_concert(attack.pitch, bar.fifths, bar.mode)
        start, stop = score.time([note.start, note.stop]) - start_seconds
        pitches.append(
            BassNote(
                float(start),
                float(stop),
                attack.pitch,
                f"{step}{accidental[alter]}{octave}",
                note.stop - note.start,
                bar_index + 1,
                phase,
            )
        )
    return tuple(sorted(pitches, key=lambda note: (note.start, note.pitch)))


def read_window(path: Path, first_sample: int, last_sample: int) -> np.ndarray:
    """Read only the required part of the recording on the common sample grid."""
    if not 0 <= first_sample < last_sample:
        raise ValueError("Expected a positive audio window")
    with soundfile.SoundFile(path) as audio:
        if audio.channels != 2:
            raise ValueError(f"Expected a stereo source: {path}")
        divisor = math.gcd(audio.samplerate, RATE)
        up, down = RATE // divisor, audio.samplerate // divisor
        # Round the input start to a resampling phase shared with time zero.
        frame_start = (first_sample // up) * down
        frame_stop = math.ceil(last_sample / up) * down
        if frame_stop > audio.frames:
            raise ValueError(f"Selected window extends beyond the source: {path}")
        # Pad the retained input window to let the resampler see real neighbors.
        pad = 32 * down if up != down else 0
        padded_start = max(0, frame_start - pad)
        padded_end = min(audio.frames, frame_stop + pad)
        audio.seek(padded_start)
        samples = audio.read(padded_end - padded_start, dtype="float32", always_2d=True)
    if up != down:
        samples = resample_poly(samples, up, down, axis=0)
    offset = first_sample - (padded_start // down) * up
    window = samples[offset : offset + last_sample - first_sample]
    if len(window) != last_sample - first_sample or not np.isfinite(window).all():
        raise ValueError(f"Incomplete or invalid audio excerpt: {path}")
    return window


def bass_audition(notes: tuple[BassNote, ...], frames: int) -> np.ndarray:
    """A fixed harmonic oscillator emphasizes the written bass rhythm."""
    audio = np.zeros(frames, dtype=np.float32)
    weights = (1.0, 0.55, 0.35, 0.23, 0.12, 0.08, 0.055, 0.04)
    for note in notes:
        start, stop = round(note.start * RATE), round(note.stop * RATE)
        lo, hi = max(0, start), min(frames, stop)
        if lo >= hi:
            continue
        frequency = 440 * 2 ** ((note.pitch - 69) / 12)
        age = np.arange(lo - start, hi - start) / RATE
        remaining = np.arange(stop - lo - 1, stop - hi - 1, -1) / RATE
        envelope = np.minimum(age / 0.012, 1) * np.minimum(remaining / 0.014, 1)
        wave = sum(
            weight * np.sin(age * (2 * np.pi * harmonic * frequency))
            for harmonic, weight in enumerate(weights, 1)
            if harmonic * frequency < RATE / 2
        )
        audio[lo:hi] += wave * envelope
    return np.repeat(audio[:, None], 2, axis=1)


def level_match(waves: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], float]:
    """Apply short boundary fades and a common unclipped broadband RMS target."""
    prepared = {}
    rms = {}
    for key, wave in waves.items():
        wave = wave.copy()
        fade = min(round(0.014 * RATE), len(wave) // 2)
        if fade:
            ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
            wave[:fade] *= ramp[:, None]
            wave[-fade:] *= ramp[::-1, None]
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError(f"Invalid excerpt: {key}")
        rms[key] = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
        if rms[key] < 1e-8:
            raise ValueError(f"Excerpt has no usable signal: {key}")
        prepared[key] = wave
    target = min(0.085, *(rms[key] * 0.92 / np.max(np.abs(wave)) for key, wave in prepared.items()))
    return {key: wave * (target / rms[key]) for key, wave in prepared.items()}, float(target)


def encode_wav(wave: np.ndarray) -> str:
    file = io.BytesIO()
    soundfile.write(file, wave, RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(file.getvalue()).decode("ascii")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def readback_and_pdf(root: Path, label: str, ledger: str, ledger_hash: str) -> tuple[Path, Path]:
    """Verify the sealed readback and released score links without opening reference material."""
    proof = root / EDITION_PROOFS / label
    report_path = proof / "readback/report.json"
    freeze_path = proof / "readback/freeze.json"
    wave = proof / "readback/ensemble.wav"
    seal = json.loads((proof / "readback/seal.json").read_bytes())
    for file in (wave, report_path):
        expected = seal["outputs"][file.relative_to(root).as_posix()]
        if sha256(file) != expected:
            raise ValueError(f"Readback seal digest mismatch: {file}")
    if sha256(freeze_path) != seal["freeze"]:
        raise ValueError(f"Readback freeze digest mismatch: {label}")
    frozen = json.loads(freeze_path.read_bytes())
    report = json.loads(report_path.read_bytes())
    info = soundfile.info(wave)
    if (
        frozen["settings"]["origin_seconds"] != 0
        or frozen["settings"]["mode"] != "readback"
        or frozen["settings"]["phrase_timing"]
        or frozen["inputs"][ledger] != ledger_hash
        or report["score_sha256"] != ledger_hash
        or report["sha256"] != seal["outputs"][wave.relative_to(root).as_posix()]
        or report["samples"] != info.frames
        or info.samplerate != RATE
        or info.channels != 2
    ):
        raise ValueError(f"Readback does not document the written audio clock: {label}")
    edition = proof / "edition"
    audit = json.loads((edition / "audit.json").read_bytes())
    pdf = edition / "conductor.pdf"
    if audit["score_sha256"] != ledger_hash:
        raise ValueError(f"Conductor PDF describes a different score: {label}")
    if sha256(pdf) != audit["files_sha256"]["conductor.pdf"]:
        raise ValueError(f"Conductor PDF digest mismatch: {label}")
    return wave, pdf


def note_summary(notes: tuple[BassNote, ...]) -> dict:
    pitches = ", ".join(sorted({note.spelling for note in notes}))
    counts = Counter(note.ticks for note in notes if note.start >= -1e-8)
    ticks, common = counts.most_common(1)[0] if counts else (0, 0)
    return {"pitch": pitches, "attacks": sum(counts.values()), "ticks": ticks, "common": common}
