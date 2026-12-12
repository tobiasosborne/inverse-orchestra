"""Signal-only initial estimates and section instrument fitting."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import soxr
from scipy import sparse
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from orchestra.evidence import Event, decode_events, posteriors
from orchestra.parts import PARTS, PERC

from .instruments import MODEL, H, K, f0

FPS = 25
B = 432
LOW = 16.0
AX = LOW + np.arange(B) / 4
CACHE = Path("runs/inverse")
OUT = Path("outputs/resynthesis")


def build():
    src = Path(__file__).with_name("search.cpp")
    library = CACHE / "search.so"
    CACHE.mkdir(parents=True, exist_ok=True)
    if not library.exists() or library.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                "g++",
                "-O3",
                "-ffast-math",
                "-march=native",
                "-shared",
                "-fPIC",
                "-std=c++17",
                str(src),
                "-o",
                str(library),
            ],
            check=True,
        )
    fn = ct.CDLL(str(library.resolve())).climb
    fp = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [fp] * 5 + [ct.c_int] * 4 + [ct.c_float, fp]
    fn.restype = None
    return fn


def signal_features(audio, rate):
    """Smoothed log-frequency RMS, stereo balance and local level, 25 Hz."""
    n = 4096
    win = np.hanning(2400).astype(np.float32)
    hz = np.arange(1, n // 2 + 1) * 16000 / n
    ix = (69 + 12 * np.log2(hz / 440) - LOW) * 4
    rows = np.rint(ix).astype(int)[:, None] + np.arange(-5, 6)
    weight = np.exp(-0.5 * ((rows - ix[:, None]) / 1.05) ** 2)
    weight /= weight.sum(1, keepdims=True)
    mask = (rows >= 0) & (rows < B)
    filt = sparse.csr_matrix(
        (weight[mask].astype("f"), (rows[mask], np.nonzero(mask)[0])), shape=(B, len(ix))
    )
    T = int(np.ceil(len(audio) * FPS / rate))
    channels = []
    for ch in range(audio.shape[1]):
        wave = soxr.resample(audio[:, ch], rate, 16000)
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, (1200, 1800)), 2400)[::640][
            :T
        ]
        blocks = []
        for start in range(0, T, 512):
            spec = abs(rfft(frames[start : start + 512] * win, n=n, workers=2)[:, 1:]) ** 2
            blocks.append((filt @ spec.T).T.copy() * (2 / (n * (win**2).sum())))
        channels.append(np.vstack(blocks))
    y = np.sqrt(sum(channels) / len(channels))
    pan = (channels[-1] - channels[0]) / (sum(channels) + 1.0e-14)
    rms = np.linalg.norm(y, axis=1)
    scale = gaussian_filter1d(maximum_filter1d(rms, 7), 2).clip(
        min=max(np.median(rms) * 0.055, 1.0e-6)
    )
    # Apparent release time, including instrumental decay. This parameter
    # is restricted to a short range to avoid explaining missing notes as room.
    decay = scale[:-10] / scale[10:] if T > 12 else np.ones(2)
    tau = float(np.clip(4.0 / np.log(max(1.1, np.percentile(decay, 97))), 1.3, 4.0))
    return np.ascontiguousarray(y / scale[:, None], dtype="f"), pan, scale, tau


def kernels(cents):
    freq = f0(np.arange(128))[:, None] * 2 ** (cents / 1200) * np.arange(1, H + 1)
    pitch = 69 + 12 * np.log2(freq / 440)
    sigma = np.sqrt(0.265**2 + (67 / freq) ** 2)
    w = np.exp(-0.5 * ((AX[None, None] - pitch[:, :, None]) / sigma[:, :, None]) ** 2)
    w /= w.sum(2, keepdims=True).clip(min=1e-10)
    w[freq > 7500] = 0
    return w.astype("f")


def dictionary(model, kernel):
    avg = 0.20 * model[:, :, 1, 0] + 0.80 * model[:, :, 1, 1]
    bank = np.sqrt(np.einsum("kph,phb->kpb", avg**2, kernel))
    bank /= np.linalg.norm(bank, axis=2, keepdims=True).clip(min=1.0e-8)
    return np.ascontiguousarray(bank, dtype="f")


def propose(d, T, probabilities=None):
    w = dict(np.load("weights/sections.npz"))
    pr, post = posteriors(d, w) if probabilities is None else probabilities
    events = decode_events(d, pr, post)
    meta = d["meta"]
    key = {(float(a), int(p)): i for i, (a, _, p, *_) in enumerate(meta)}
    used = {}
    vec = []
    opts = []
    baseline = []
    drums = []

    def add(a, b, p, k, prob, aff, idx, is_base, roll=False):
        if a >= T / FPS or a < 0:
            return
        s = min(T - 1, round(a * FPS))
        e = min(T, max(s + 1, round(b * FPS)))
        initial = 0.23 + 0.12 * prob if is_base else 0
        row = [s, e, k, p, initial, prob, aff, idx, roll, len(baseline) if is_base else -1]
        cand = [[k, p, 0.0]]
        if idx >= 0 and not roll:
            for j in np.argsort(-post[idx])[:4]:
                if j == k or post[idx, j] < 0.105 or len(cand) >= 3:
                    continue
                q = post[idx, j]
                cand.append([int(j), p, 0.115 + 0.13 * max(0.0, aff - q)])
            if probabilities is None and int(p) >= 36 and prob < 0.73:
                other = p - 12
                allowed = [j for j in (k, 10, 11, 3, 4) if PARTS[j].low <= other <= PARTS[j].high]
                if allowed:
                    cand.append([allowed[0], other, 0.28])
        cand.extend([[-1, -1, 0.0]] * (4 - len(cand)))
        opts.append(cand[:4])
        vec.append(row)
        used.setdefault(p, []).append(a)

    for n in events:
        if n.part == PERC:
            drums.append(n)
            continue
        idx = key.get((n.start, n.pitch), -1)
        if n.start >= T / FPS:
            continue
        add(n.start, n.end, n.pitch, n.part, n.confidence, n.affinity, idx, True, n.roll)
        baseline.append(n)
    for i in np.argsort(-pr):
        if pr[i] < 0.155:
            break
        a, b, p = map(float, meta[i, :3])
        p = int(p)
        k = int(post[i].argmax())
        if post[i, k] < 0.13 or any(abs(a - t) < 0.086 for t in used.get(p, [])):
            continue
        add(a, b, p, k, float(pr[i]), float(post[i, k]), int(i), False)
    return (
        np.array(vec, dtype="f").reshape(-1, 10),
        np.array(opts, dtype="f").reshape(-1, 4, 3),
        baseline,
        drums,
    )


def search(y, bank, vec, opts, tau, sweeps):
    r = y.copy()
    result = np.zeros((len(vec), 6), "f")
    trace = np.zeros(sweeps + 1, "f")
    build()(r, bank, vec, opts, result, len(y), B, len(vec), sweeps, tau, trace)
    return result, r, trace / max(1e-8, float(np.square(y).sum()))


def learn(y, pan, bank, kernel, residual, sol, vec, model):
    """Regularized shared gain per section, harmonic and pitch region.
    Estimate on residual after subtracting the other voices in the mix.
    """
    gain = np.zeros((K, 128, H))
    weights = np.zeros_like(gain)
    stereo = np.zeros(K)
    support = np.zeros(K)
    for v, z in zip(vec, sol):
        a, b, k, p = map(int, z[:4])
        amp = z[4]
        if amp < 0.045 or b - a < 2 or v[5] < 0.48:
            continue
        sl = slice(a, min(a + 13, b))
        tpl = bank[k, p]
        # Matched filter ratio, with bounded influence for unisons.
        est = np.maximum(residual[sl].mean(0) + amp * tpl, 0)
        base = tpl * amp
        active = kernel[p]
        ratio = np.log((active @ est + 0.003) / (active @ base + 0.003)).clip(-1.0, 1.0)
        w = (active @ base).clip(0, 0.15) * v[5]
        gain[k, p] += w * ratio
        weights[k, p] += w
        stereo[k] += amp * np.mean(pan[sl] @ (tpl**2))
        support[k] += amp
    smooth = lambda a: gaussian_filter1d(a, 5.0, axis=1)
    update = (smooth(gain) / (smooth(weights) + 0.055)).clip(-0.52, 0.52)
    tuned = model * np.exp(update[:, :, None, None, :])
    tuned /= np.linalg.norm(tuned, axis=-1, keepdims=True).clip(min=1e-8)
    return (
        tuned.astype("f"),
        (stereo / (support + 1.5)).clip(-0.68, 0.68).astype("f"),
        update.astype("f"),
    )


def unpack(vec, sol, options, meta, initial, seconds):
    """Move observed times only by the chosen number of discrete frame steps."""
    out = []
    amounts = []
    for i, (v, z) in enumerate(zip(vec, sol)):
        if z[4] <= 0:
            continue
        s, e, k, p = map(int, z[:4])
        idx = int(v[7])
        if v[9] >= 0:
            anchor = initial[int(v[9])]
            start, end = anchor.start, anchor.end
        else:
            start, end = map(float, meta[idx, :2])
        start = max(0.0, start + (s - int(v[0])) / FPS)
        end = min(seconds, max(start + 0.018, end + (e - int(v[1])) / FPS))
        if end <= start:
            continue
        out.append(Event(start, end, p, k, float(v[5]), float(v[6]), bool(v[8])))
        amounts.append([start, end, p, k, float(z[4]), float(v[8]), i])
    return sorted(out, key=lambda a: a.start), np.asarray(amounts).reshape(-1, 7)


def fit(audio, sr, d, model=None, probabilities=None):
    y, pan, level, tau = signal_features(audio, sr)
    vec, opts, base, drums = propose(d, len(y), probabilities)
    if not len(vec):
        raise ValueError("No pitched events")
    kernel = kernels(float(d["tuning"][0]))
    if model is None:
        model = np.load(MODEL)["envelopes"]
    D = dictionary(model, kernel)
    sol, res, tr0 = search(y, D, vec, opts, tau, 2)
    calibrated, balance, gain = learn(y, pan, D, kernel, res, sol, vec, model)
    bank = dictionary(calibrated, kernel)
    fixed, _, _tr1 = search(y, bank, vec, opts, tau, 2)
    result, _, tr = search(y, bank, vec, opts, tau, 6)
    seconds = len(audio) / sr
    drum_rows = [
        [e.start, min(e.end, seconds), e.pitch, PERC, 0.29, 0, -1]
        for e in drums
        if e.start < seconds
    ]
    data = {
        "tuning": d["tuning"][0],
        "tau": tau,
        "sr": sr,
        "length": len(audio),
        "level": level,
        "pan": balance,
        "gain": gain,
        "model": calibrated,
        "base_model": model,
    }
    raw = np.column_stack([vec[:, :5], np.zeros(len(vec))])
    for name, z in [("initial", raw), ("fixed", fixed), ("edited", result)]:
        ev, table = unpack(vec, z, opts, d["meta"], base, seconds)
        data[name] = np.vstack([table, np.array(drum_rows).reshape(-1, 7)])
    before = vec[:, 4] > 0
    after = result[:, 4] > 0
    both = before & after
    stats = {
        "before": int(before.sum()),
        "after": int(after.sum()),
        "added": int(sum(after & ~before)),
        "deleted": int(sum(before & ~after)),
        "changed_section": int(sum(both & (vec[:, 2] != result[:, 2]))),
        "changed_pitch": int(sum(both & (vec[:, 3] != result[:, 3]))),
        "changed_onset": int(sum(both & (vec[:, 0] != result[:, 0]))),
        "changed_end": int(sum(both & (vec[:, 1] != result[:, 1]))),
        "decay_frames": tau,
        "initial_search": tr0.tolist(),
        "calibrated_search": tr.tolist(),
        "percussion": len(drum_rows),
    }
    return data, stats, sorted(ev + drums, key=lambda v: v.start)


def process(path, cache, out):
    import json
    import time

    import soundfile as sf

    from orchestra.listen import sha

    start = time.monotonic()
    d = dict(np.load(cache))
    if sha(path) != str(d["sha256"]):
        raise ValueError(f"Cache mismatch {path}")
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    data, stats, ev = fit(x, sr, d)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "performance.npz", **data)
    (out / "search.json").write_text(json.dumps(stats, indent=2))
    (out / "events.json").write_text(json.dumps([e.__dict__ for e in ev]))
    print(path, round(time.monotonic() - start, 1), stats, flush=True)


if __name__ == "__main__":
    import sys

    for i in sys.argv[1:] or "41235":
        process(Path(f"data/mahler/{i}.mp3"), Path(f"runs/mahler/{i}.npz"), OUT / i)
