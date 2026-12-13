"""Play a timed or strictly written solo line in the room of its accompanying orchestra."""

from dataclasses import replace

import numpy as np

from experiments.cantabile import Line, Player, Tone
from experiments.colours import blocks
from symphony.performance import PerformanceConfig, PlayerSpec, RenderToggles, StreamingStageMixer
from symphony.solo import VOCAL

SR = 24000


def stem_level(x, sr=SR):
    width = sr // 10
    frames = len(x) // width
    if not frames:
        raise ValueError("Empty signal")
    levels = np.sqrt(
        np.mean(np.reshape(x[: frames * width], (frames, -1)).astype(float) ** 2, axis=1)
    )
    active = levels[levels > max(1.0e-7, 0.035 * levels.max())]
    if not len(active):
        raise ValueError("Silent stem")
    return float(np.quantile(active, 0.72))


def chair_mix(y, room):
    seat = PlayerSpec(
        "Solo", "S12D01", 12, 1, 0, 1, "Voice", role="soloist", seed=97, stage_x=-0.03, stage_y=0.18
    )
    mixer = StreamingStageMixer((seat,), room, SR)
    output = np.empty((len(y), 2), np.float32)
    width = 4 * SR
    for i in range(0, len(y), width):
        part = y[i : i + width]
        output[i : i + len(part)] = mixer.process_block({"Solo": part}, len(part))
    return output


def vocal_line(score, mode, session):
    if mode == "readback":
        # No exposure to acoustic onset, duration, confidence or fitted
        # pitch motion, vowels and dynamics from a performance session.
        rows = sorted(
            (n.start, n.stop, a.pitch, a.velocity) for n, a in score.rows() if a.part in VOCAL
        )
        return Line(
            "A",
            tuple(
                Tone(float(score.time(x)), float(score.time(y)), pitch, "o", v)
                for x, y, pitch, v in rows
            ),
        ), Player(vibrato_depth=0.74)
    if mode != "performance":
        raise ValueError("Expected performance or readback")
    line = Line(session["role"], tuple(Tone(**v) for v in session["tones"]))
    actual = [(a.start, a.end, a.pitch) for a in score.attacks if a.part in VOCAL]
    if actual != [(a.start_s, a.end_s, a.pitch) for a in line.tones]:
        raise ValueError("The singer's pitch or timing is different from the source ledger")
    return line, Player(**session["player"])


def render(score, bank, orchestra, mode, session=None, *, seed=785):
    phrase, voice = vocal_line(score, mode, session)
    cfg = PerformanceConfig(
        mode=mode, max_workers=1, seed=seed, toggles=RenderToggles(phrase_timing=False)
    )
    ensemble = replace(score, notes=tuple(n for n, a in score.rows() if a.part not in VOCAL))
    instrumental = np.vstack([block.audio for block in blocks(ensemble, orchestra, cfg)])
    seconds = max(len(instrumental) / SR, phrase.tones[-1].end_s + cfg.tail_seconds)
    singing = bank.solo(phrase, seconds=seconds, player=voice, seed=seed)
    x = chair_mix(singing, cfg.room)
    backing = np.pad(instrumental, ((0, len(x) - len(instrumental)), (0, 0)))
    # Balance the typical active levels of the two stems. One common
    # adjustment then preserves the relative levels and silence.
    ratio = 1.14 * stem_level(backing) / stem_level(x)
    solo = x * ratio
    together = solo + backing
    gain = 0.90 / max(abs(x).max() * ratio, abs(backing).max(), abs(together).max())
    return {"ensemble": together * gain, "solo": solo * gain, "orchestra": backing * gain}, {
        "mode": mode,
        "notes": len(phrase.tones),
        "sample_rate": SR,
        "seconds": len(x) / SR,
        "ratio": float(ratio),
        "common_gain": float(gain),
        "source": "written events and IR velocities"
        if mode == "readback"
        else "measured events and phrase controls",
    }
