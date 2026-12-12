"""One oscillator phase per harmonic for the whole note. Replay needs no recording."""

import ctypes as ct

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

from orchestra.parts import PARTS, PERC

from .score import TMP, build


def inputs(path, d):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if int(np.float32(len(x))) != len(x):
        x = x[: len(x) // 32 * 32]
    return (x, *controls(d), sr, float(d["tuning"]))


def controls(d):
    shape = d["model"][:, :, 1].copy()
    shape[PERC] = 1 / np.sqrt(40)
    return gaussian_filter1d(d["level"], 2).astype("f"), shape.astype("f"), d["balance"].astype("f")


def offsets(notes, times, grid, gate):
    pulses = notes[:, :2] / 12
    clock = np.interp(pulses, np.arange(len(grid)), grid)
    return np.column_stack(
        [
            times[:, 0] - clock[:, 0],
            times[:, 1] - times[:, 0].astype(float) - gate * (clock[:, 1] - clock[:, 0]),
        ]
    )


def sounding(notes, grid, gate, deviation):
    clock = np.interp(notes[:, :2] / 12, np.arange(len(grid)), grid)
    attack = np.maximum(clock[:, 0] + deviation[:, 0], 0.0)
    release = attack + gate * (clock[:, 1] - clock[:, 0]) + deviation[:, 1]
    return np.column_stack([attack, np.maximum(attack + 0.019, release)]).astype("f")


def save(state, d, path):
    chosen = state.chosen >= 0
    notes = state.rows[state.chosen[chosen]]
    level, profile, pan = controls(d)
    np.savez_compressed(
        path,
        notes=notes[:, :4].astype("i"),
        gate=notes[:, 9],
        site_ids=np.flatnonzero(chosen),
        deviation=offsets(notes, notes[:, 7:9].astype("f"), state.grid.times, notes[:, 9]),
        phases=state.phases[chosen],
        amplitudes=state.gain[chosen],
        level=level,
        profile=profile,
        pan=pan,
        master=state.stats[9],
        rate=d["rate"],
        length=len(state.rendered),
        tuning=d["tuning"],
        release=float(d["tau"]) / 25,
        grid=state.grid.times,
        bars=state.grid.bars,
        denominator=getattr(state.grid, "unit", 4),
    )
    gain = min(1.0, 0.86 / max(0.001, float(np.max(abs(state.rendered)))))
    sf.write(path.with_suffix(".flac"), gain * state.rendered, int(d["rate"]), subtype="PCM_24")
    return gain


def replay(path, edit=None):
    build()
    lib = ct.CDLL(str((TMP / "infer.so").resolve()))
    fn = lib.play
    f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [f, ct.c_int] + [f] * 6 + [ct.c_int]
    fn.restype = None
    a = dict(np.load(path))
    if edit is not None:
        edit(a)
    a["times"] = sounding(a["notes"], a["grid"], a["gate"], a["deviation"])
    n = len(a["notes"])
    parts = len(PARTS)
    if (
        a["notes"].shape != (n, 4)
        or a["phases"].shape != (n, 40)
        or a["times"].shape != (n, 2)
        or a["amplitudes"].shape != (n,)
    ):
        raise ValueError("Bad notes")
    if (
        a["profile"].shape != (parts, 128, 2, 40)
        or a["pan"].shape != (parts,)
        or not len(a["level"])
    ):
        raise ValueError("Bad model")
    if np.any(a["notes"][:, 2:] < 0) or np.any(a["notes"][:, 2:] >= [parts, 128]):
        raise ValueError("Invalid instrument or pitch")
    if len(a["level"]) < int(np.ceil(int(a["length"]) * 25 / int(a["rate"]))):
        raise ValueError("Truncated level track")
    if not all(np.isfinite(a[k]).all() for k in a):
        raise ValueError("Nonfinite parameter")
    if a["pan"].ndim != 1 or np.any(abs(a["pan"]) > 1) or abs(float(a["tuning"])) > 100:
        raise ValueError("Invalid instrument settings")
    if (
        not (a["times"] >= 0).all()
        or a["times"].max(initial=0) > int(a["length"]) / int(a["rate"]) + 10
    ):
        raise ValueError("Invalid timing")
    output = np.zeros((int(a["length"]), 2), "f")
    settings = np.asarray([a["rate"], len(output), a["tuning"], a["release"], a["master"]], "f")
    if (
        int(settings[1]) != len(output)
        or not 8000 <= settings[0] <= 192000
        or not 0 < settings[3] < 5
    ):
        raise ValueError("Bad controls")
    rows = np.r_[
        a["times"].flatten(), np.column_stack([a["notes"][:, 2:4], a["amplitudes"]]).flatten()
    ].astype("f")
    fn(rows, n, a["phases"], output, settings, a["level"], a["profile"], a["pan"], len(a["level"]))
    return output, int(a["rate"])
