"""Verify local readbacks and summarize evidence in the draft's clock."""

import json
from bisect import bisect_right
from itertools import pairwise
from math import isfinite
from pathlib import Path

import numpy as np
import soundfile

from experiments.provenance import file_sha256
from symphony.performance import PERFORMANCE_VERSION, PerformanceConfig, build_conductor_map
from symphony.performance.config import stable_hash
from symphony.score import PPQ

_LEGACY_VERSION = "inverse-orchestra/performance-1"
_ONSET_THRESHOLD = 0.1


def section_audit(score):
    """Report input evidence by attack's written measure without consulting a grade."""
    starts = [bar.start for bar in score.bars]
    cuts = [*starts, score.bars[-1].stop]
    score_times = list(map(float, score.time(cuts)))
    per_bar = [[] for _ in starts]
    predicted = score.time([note.start for note in score.notes])
    for (note, attack), expected in zip(score.rows(), predicted, strict=True):
        i = bisect_right(starts, note.start) - 1
        per_bar[i].append((abs(attack.start - expected), attack.confidence, attack.affinity))

    def profile(samples):
        if not samples:
            return {"attacks": 0, "confidence": None, "affinity": None, "p90ms": None, "outside": 0}
        drift, confidence, affinity = np.asarray(samples).T
        return {
            "attacks": len(samples),
            "confidence": round(float(np.median(confidence)), 4),
            "affinity": round(float(np.median(affinity)), 4),
            "p90ms": round(float(np.percentile(drift, 90) * 1000), 1),
            "outside": int(np.count_nonzero(drift > _ONSET_THRESHOLD + 1e-8)),
        }

    first = 0 if score.bars[0].short else 1
    measures = []
    for i, (bar, samples) in enumerate(zip(score.bars, per_bar, strict=True)):
        duration = score_times[i + 1] - score_times[i]
        measures.append(
            {
                "number": i + first,
                "tick": bar.start,
                "stopTick": bar.stop,
                "meter": list(bar.meter),
                "fifths": bar.fifths,
                "mode": bar.mode,
                "qpm": round(60 * (bar.stop - bar.start) / (PPQ * duration), 1),
                "partial": bar.short,
                **profile(samples),
            }
        )
    return {
        "scoreTimes": [round(t, 6) for t in score_times],
        "measures": measures,
        "summary": profile([value for bars in per_bar for value in bars]),
        "thresholdMs": round(_ONSET_THRESHOLD * 1000),
    }


def _saved_readback(score, score_hash, audio, info, folder):
    report_path = folder / "report.json"
    manifest_path = folder / "manifest.json"
    report = json.loads(report_path.read_bytes())
    render = json.loads(manifest_path.read_bytes())
    if (
        report["ledger"] != score_hash
        or report["attacks"] != len(score.notes)
        or report["desks"] != len(score.chairs)
        or report["files"]["mix.wav"] != file_sha256(audio)
        or report["files"]["manifest.json"] != file_sha256(manifest_path)
    ):
        raise ValueError(f"Readback provenance disagrees with the score or WAV in {folder}")
    cfg = render["config"]
    version = render["version"]
    if (
        version not in (_LEGACY_VERSION, PERFORMANCE_VERSION)
        or version != cfg["version"]
        or render["mode"] != report["mode"]
        or render["mode"] != cfg["mode"]
        or render["sample_rate"] != info.samplerate
        or cfg["sample_rate"] != info.samplerate
        or render["config_sha256"] != stable_hash(cfg)
    ):
        raise ValueError(f"Unsupported or altered readback configuration in {folder}")
    expected_score = score_hash
    if version == _LEGACY_VERSION:
        # Version 1 hashes the canonical ledger fields without PPQ or a trailing newline.
        expected_score = stable_hash(
            {k: v for k, v in score.payload().items() if k != "ticks_per_quarter"}
        )
    if expected_score != render["score_sha256"]:
        raise ValueError(f"Renderer score fingerprint disagrees in {folder}")
    origin = float(render["window_start_s"])
    duration = info.frames / info.samplerate
    if (
        not isfinite(origin)
        or abs(report["seconds"] - duration) > 1e-5
        or abs(render["window_end_s"] - origin - duration) > 2.0 / info.samplerate
    ):
        raise ValueError(f"Render window does not match the WAV in {folder}")
    return render, origin


def audio_timeline(score, score_hash, path, *, origin=None, receipt=None):
    """Map written bar starts to the WAV, identifying inferred origins explicitly."""
    path = Path(path)
    info = soundfile.info(path)
    if info.format not in ("WAV", "WAVEX", "RF64") or info.frames < 1:
        raise ValueError(f"Expected a local WAV file with audio: {path}")
    ticks = [*(bar.start for bar in score.bars), score.bars[-1].stop]
    base = np.asarray(score.time(ticks))
    times = base
    fallback = []
    drift = None
    if receipt is not None:
        if origin is not None:
            raise ValueError("A saved render defines its own origin")
        rendered, origin = _saved_readback(score, score_hash, path, info, Path(receipt))
        fallback = rendered.get("fallback_chairs", [])
        if rendered["mode"] == "readback":
            # The version-2 changes left build_conductor_map identical to version 1.
            config = PerformanceConfig.from_dict(
                {**rendered["config"], "version": PERFORMANCE_VERSION}
            )
            conductor = build_conductor_map(score, config)
            times = np.interp(ticks, conductor.ticks, conductor.times_s)
            drift = round(float(np.max(abs(times - base)) * 1000), 1)
            sync = "rendered"
        else:
            # The renderer follows measured attacks in this mode. The bar clock locates passages.
            sync = "hearing"
    else:
        sync = "supplied" if origin is not None else "assumed"
        origin = 0.0 if origin is None else float(origin)
    if not isfinite(origin):
        raise ValueError("Expected a finite WAV origin")

    duration = info.frames / info.samplerate
    times = [float(t) - origin for t in times]
    available = sum(max(a, 0) < min(b, duration) for a, b in pairwise(times))
    if not available:
        raise ValueError(f"WAV and draft clock have no overlapping measures: {path}")
    return {
        "cuts": times,
        "duration": round(duration, 6),
        "sampleRate": info.samplerate,
        "covered": available,
        "origin": origin,
        "sync": sync,
        "maxClockAdjustmentMs": drift,
        "fallbackChairs": fallback,
    }
