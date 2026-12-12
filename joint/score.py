"""Finite conditional score posterior on a tempo path with discrete performance variants."""

import ctypes as ct
import os
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inverse.analysis import FPS, dictionary, kernels
from orchestra.evidence import Event
from orchestra.notation import Chord, Score, tonality
from orchestra.parts import PARTS, PERC
from orchestra.pulse import Grid, Q

from .observations import TMP


@dataclass(frozen=True)
class Site:
    time: float
    end: float
    pitch: int
    confidence: float
    options: tuple
    second: bool
    original: bool
    roll: bool = False


def sites(d):
    # One principal site per local peak plus a second site for likely doublings.
    # A rejected peak is eligible to return in the sampler.
    meta = d["meta"]
    pr = d["pr"]
    post = d["post"]
    lookup = {(float(a), int(p)): i for i, (a, _, p, *_) in enumerate(meta)}
    kept = defaultdict(list)
    for n in d["base"]:
        kept[lookup.get((n.start, n.pitch), -1)].append(n)
    order = [i for i in kept if i >= 0]
    order.extend(int(i) for i in np.argsort(-pr) if pr[i] > 0.14 and i not in kept)
    taken = set()
    out = []
    for i in order:
        t, e, p = meta[i, :3]
        t = float(t)
        p = int(p)
        if t >= float(d["seconds"]) or t < 0:
            continue
        stamp = round(t * 1000)
        if not kept.get(i) and any((p, z) in taken for z in range(stamp - 74, stamp + 75)):
            continue
        ids = np.argsort(-post[i])
        if post[i, ids[0]] <= 0:
            continue
        taken.add((p, stamp))
        choices = []
        for k in ids[:3]:
            if choices and post[i, k] < max(0.085, 0.18 * post[i, ids[0]]):
                continue
            choices.append((int(k), p, float(post[i, k])))
        # Octave confusions are proposed as replacements of weak notes.
        if pr[i] < 0.71:
            k = choices[0][0]
            for other in (p - 12, p + 12):
                if PARTS[k].low <= other <= PARTS[k].high:
                    choices.append((k, other, choices[0][2] * 0.14))
        out.append(Site(t, float(e), p, float(pr[i]), tuple(choices), False, i in kept))
        if len(kept.get(i, ())) > 1 or (
            pr[i] > 0.44 and post[i, ids[1]] > 0.235 and max(ids[:2]) < 12
        ):
            out.append(
                Site(
                    t,
                    float(e),
                    p,
                    float(post[i, ids[1]]),
                    ((int(ids[1]), p, float(post[i, ids[1]])),),
                    True,
                    len(kept.get(i, ())) > 1,
                )
            )
    for n in kept.get(-1, []):
        if n.start < d["seconds"]:
            out.append(
                Site(
                    n.start,
                    n.end,
                    n.pitch,
                    n.confidence,
                    ((n.part, n.pitch, n.affinity),),
                    False,
                    True,
                    n.roll,
                )
            )
    from dataclasses import replace

    return sorted(
        (replace(z, end=min(z.end, float(d["seconds"]))) for z in out), key=lambda a: a.time
    )


def build():
    src = Path(__file__).with_name("infer.cpp")
    so = TMP / "infer.so"
    TMP.mkdir(parents=True, exist_ok=True)
    if not so.exists() or so.stat().st_mtime < max(
        src.stat().st_mtime,
        src.with_name("pcm.hpp").stat().st_mtime,
        Path(__file__).stat().st_mtime,
    ):
        target = so.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffast-math",
                "-march=native",
                "-fPIC",
                "-shared",
                src,
                "-o",
                target,
                "-lfftw3f",
            ],
            check=True,
        )
        target.replace(so)
    fn = ct.CDLL(str(so.resolve())).infer
    fp = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fn.argtypes = (
        [fp, fp, fp, ip]
        + [ct.c_int] * 6
        + [ct.c_float] * 3
        + [ct.c_int] * 2
        + [ip, fp, fp, fp, fp, ip, ct.c_int]
        + [fp] * 8
        + [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"), ip, fp]
    )
    fn.restype = ct.c_int
    return fn


def stereo(d, model=None):
    """Normalized mid magnitude and signed side evidence, in a shared stereo image."""
    mono = d["y"]
    pan = d["pan"].astype("f")
    mix = np.column_stack([mono, 0.5 * mono * pan]).astype("f")
    active = d["model"] if model is None else model
    bank = dictionary(active, kernels(float(d["tuning"])))
    # A generic broad transient is available for unpitched hits.
    bank[PERC] = 1 / np.sqrt(bank.shape[-1])
    D = np.concatenate([bank, bank * 0.5 * d["balance"][:, None, None]], axis=2)
    D /= np.linalg.norm(D, axis=2, keepdims=True).clip(min=1e-8)
    return np.ascontiguousarray(mix), np.ascontiguousarray(D, dtype="f")


def proposals(grid, records, T):
    """S=(start tick, end tick, section, pitch), P=(sounding start/end, level).
    A note has a small physical timing allowance and either a held or a
    detached articulation. It cannot freely retime itself to fit the data.
    """
    slots = grid.slots()
    sec = grid.time(slots)
    meter = np.zeros(slots[-1] + 1, bool)
    meter[grid.bars] = 1
    rows = []
    bounds = [0]
    for r in records:
        i = np.searchsorted(sec, r.time)
        js = range(max(0, i - 2), min(len(sec) - 1, i + 2))
        attack = min(abs(sec[j] - r.time) for j in js)
        prior = -np.log(max(0.001, r.confidence) / max(0.001, 1 - r.confidence))
        prior += -0.34 if r.second else -0.48
        prior += -0.24 if r.original else 0.25
        if r.options[0][0] == PERC:
            prior -= 1
        e0 = np.searchsorted(sec, r.end)
        variants = []
        for j in js:
            a = int(slots[j])
            t = sec[j]
            err = abs(t - r.time)
            if err > max(0.095, attack + 0.045):
                continue
            lag = max(-0.035, min(0.035, r.time - t))
            hit = max(0.0, t + lag)
            first = min(T - 1, round(hit * FPS))
            apos = (a % Q != 0) * (0.15 if a % 6 == 0 else 0.30) - 0.065 * meter[a]
            on_cost = 0.40 * (err / 0.065) ** 2 + apos
            # A duration can explain a short physical sound by staccato.
            # Compare plausible notated lengths on this grid.
            ends = set(range(max(j + 1, e0 - 2), min(len(slots), e0 + 4)))
            ends.update(range(j + 1, min(len(slots), j + 5)))
            if not ends:
                ends = {j + 1}
            for h in ends:
                b = int(slots[h])
                length = b - a
                span = sec[h] - t
                delta = r.end - r.time
                if abs(span - delta) > max(0.41, delta * 0.8) and h != j + 1 and h != e0:
                    continue
                choices = [(1.0, 0.0)]
                if length <= 24 and span >= 0.17:
                    choices.append((0.59, 0.31))
                for gate, art in choices:
                    sounding = hit + gate * span
                    release = sounding + max(-0.045, min(0.045, r.end - sounding))
                    last = min(T, max(first + 1, round(release * FPS)))
                    mismatch = abs(r.end - sounding) / (0.088 + 0.16 * max(0.06, delta))
                    awkward = (
                        0.0
                        if length in (3, 4, 6, 8, 12, 24, 36, 48)
                        else (0.15 if length in (9, 18) or length % 12 == 0 else 0.47)
                    )
                    ties = 0.10 * (
                        np.searchsorted(grid.bars, b - 1, side="right")
                        - np.searchsorted(grid.bars, a, side="right")
                    )
                    cost = on_cost + 0.42 * mismatch**1.5 + awkward + art + ties
                    if a % Q == 0 and b % Q == 0:
                        cost -= 0.12
                    if a % 6 == 0 and b % 6 == 0:
                        cost -= 0.07
                    variants.append((cost, a, b, first, last, hit, max(hit + 0.02, release), gate))
        variants.sort()
        best = variants[0][0]
        # Bound alternatives per site, retain an onset competitor when plausible.
        top = variants[:5]
        for x in variants[5:]:
            if x[1] != variants[0][1] and x[0] < best + 1.65:
                top.append(x)
                break
        for k, p, q in r.options:
            label = np.log(max(r.options[0][2], 0.01) / max(q, 0.01))
            for cost, a, b, first, last, hit, release, gate in top:
                rows.append(
                    (
                        a,
                        b,
                        k,
                        p,
                        first,
                        last,
                        prior + 1.18 * label + cost - best + 0.16 * min(2.0, best),
                        hit,
                        release,
                        gate,
                    )
                )
        bounds.append(len(rows))
    return np.array(rows, dtype="f8").reshape(-1, 10), np.array(bounds, "i")


@dataclass
class PathState:
    grid: Grid
    sites: list
    rows: np.ndarray
    bounds: np.ndarray
    chosen: np.ndarray
    gain: np.ndarray
    probs: np.ndarray
    off: np.ndarray
    trace: np.ndarray
    draws: np.ndarray
    weight: float
    residual: np.ndarray
    rendered: np.ndarray
    phases: np.ndarray
    stats: np.ndarray
    before: np.ndarray
    changes: np.ndarray

    def energy(self):
        return self.trace[:, 0] * self.weight + self.trace[:, 1] + self.trace[:, 2]

    def score(self, d):
        """Lossless conversion. Only color the intervals; never move, merge
        or discard a change behind the inference engine's back."""
        grouped = defaultdict(lambda: defaultdict(list))
        notes = []
        perf = []
        for i, j in enumerate(self.chosen):
            if j < 0:
                continue
            row = self.rows[j]
            a, b, k, p = map(int, row[:4])
            on, off = row[7:9]
            parts = self.rows[self.bounds[i] : self.bounds[i + 1], 2]
            part_score = self.probs[self.bounds[i] : self.bounds[i + 1]][parts == k].sum()
            n = Event(
                float(on),
                float(off),
                p,
                k,
                float(1 - self.off[i]),
                float(part_score),
                self.sites[i].roll,
                bool(row[9] < 0.9),
            )
            grouped[k][a, b].append(n)
            notes.append(n)
            perf.append([on, off, p, k, self.gain[i], n.roll, i])
        parts = {}
        for k, spans in grouped.items():
            ends = [0, 0]
            chords = []
            for (a, b), group in sorted(
                spans.items(), key=lambda item: (item[0][0], -np.mean([n.pitch for n in item[1]]))
            ):
                v = 0 if ends[0] <= a else 1
                if ends[v] > a:
                    raise ValueError(f"Three voices in {k} at {a}")
                ends[v] = b
                chords.append(Chord(a, b, tuple(sorted(group, key=lambda n: n.pitch)), v))
            parts[k] = chords
        if not notes:
            raise ValueError("All candidate notes rejected")
        key, mode = tonality(notes)
        db = 20 * np.log10(d["env"] + 1e-7)
        limits = np.percentile(db, [8, 30, 55, 77, 93])
        last = None
        dynamics = {}
        for a, b in zip(self.grid.bars, self.grid.bars[1:]):
            lo, hi = np.rint(self.grid.time([a, b]) * 50).astype(int).clip(0, len(db))
            if hi <= lo:
                continue
            level = np.searchsorted(limits, np.percentile(db[lo:hi], 58))
            if last is None or abs(last - level) >= 2:
                dynamics[int(a)] = ["pp", "p", "mp", "mf", "f", "ff"][level]
                last = level
        return Score(self.grid, parts, key, mode, dynamics), np.array(perf)


def solve(
    grid,
    records,
    acoustics,
    tau,
    weight=1.3,
    temperature=0.68,
    rounds=5,
    seed=148,
    draws=10,
    pcm=None,
    audio_weight=1.5,
    passes=1,
    table=None,
):
    mix, bank = acoustics
    residual = mix.copy()
    rows, bounds = proposals(grid, records, len(mix)) if table is None else table
    n = len(records)
    selected = np.zeros(n, "i")
    gains = np.zeros(n, "f")
    probs = np.zeros(len(rows), "f")
    off = np.zeros(n, "f")
    history = np.zeros((rounds + int(pcm is not None), 3), "f")
    samples = np.empty((draws, n), "i")
    if not n or not rounds or temperature <= 0:
        raise ValueError("Invalid inference configuration")
    if mix.ndim != 2 or bank.shape != (len(PARTS), 128, mix.shape[1]) or tau <= 0 or passes < 1:
        raise ValueError("Invalid synthesis inputs")
    if (
        bounds.shape != (n + 1,)
        or bounds[0] != 0
        or bounds[-1] != len(rows)
        or np.any(np.diff(bounds) < 1)
        or rows.shape != (len(rows), 10)
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Invalid score table")
    phases = np.zeros((n, 40), "f")
    changes = np.zeros((n, 3), "f")
    before = np.full(n, -1, "i")
    stats = np.zeros(10, "d")
    audio = level = shape = pan = settings = np.zeros(6, "f")
    if pcm is not None:
        audio, level, shape, pan, rate, cents = pcm
        if (
            audio.ndim != 2
            or audio.shape[1] != 2
            or audio.dtype != np.float32
            or not audio.flags.c_contiguous
        ):
            raise ValueError("Expected interleaved stereo float32 samples")
        if (
            shape.shape != (len(bank), 128, 2, 40)
            or len(pan) != len(bank)
            or len(level) != len(mix)
        ):
            raise ValueError("Inconsistent performance inputs")
        settings = np.array([rate, len(audio), cents, tau / 25, audio_weight, passes], "f")
        if (
            int(settings[1]) != len(audio)
            or not 8000 <= rate <= 192000
            or len(mix) < int(np.ceil(len(audio) * FPS / rate))
            or len(audio) > 1000000000
        ):
            raise ValueError("Length not exactly representable")
    rendered = np.zeros_like(audio)
    code = build()(
        residual,
        bank,
        np.ascontiguousarray(rows[:, :7], dtype="f"),
        bounds,
        n,
        len(rows),
        int(grid.bars[-1]),
        len(mix),
        mix.shape[1],
        len(bank),
        float(tau),
        weight,
        temperature,
        rounds,
        seed,
        selected,
        gains,
        probs,
        off,
        history,
        samples,
        draws,
        audio,
        rendered,
        settings,
        level,
        shape,
        pan,
        np.ascontiguousarray(rows[:, 7:9], dtype="f"),
        phases,
        stats,
        before,
        changes,
    )
    if code:
        raise ValueError("Inconsistent score proposal")
    return PathState(
        grid,
        records,
        rows,
        bounds,
        selected,
        gains,
        probs,
        off,
        history,
        samples,
        weight,
        residual,
        rendered,
        phases,
        stats,
        before,
        changes,
    )
