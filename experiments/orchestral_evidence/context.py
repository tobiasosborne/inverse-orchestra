"""Preserve neighbor context for every learned head. Keep waveform transforms tiled."""

from dataclasses import fields, replace

import numpy as np
import soundfile as sf
import torch

from experiments.polyphony import graph, pool, timing
from experiments.polyphony.acoustic import Observations, transient
from experiments.polyphony.detect import assign, join
from experiments.resonance.observe import TILE, Calibration, block, profiles, read_block

from .trace import Trace


def physical(path, notes, mono, bank, cents):
    """Use the same recording pitch for the long and short harmonic windows."""
    kernels = profiles(bank)
    body = np.empty((len(notes), 128), np.float32)
    parts = np.empty((len(notes), 12, 16), np.float32)
    calibration = Calibration(cents=cents)
    bucket = (notes[:, 0] // TILE).astype(int)
    with sf.SoundFile(path) as f:
        for b in np.unique(bucket):
            left = max(0.0, b * TILE - 0.40)
            right = min(f.frames / f.samplerate, (b + 1) * TILE + 0.85)
            x = read_block(f, left, right)
            if mono:
                x = x.mean(axis=1, keepdims=True)
            active = notes[(notes[:, 0] < right + 0.1) & (notes[:, 1] > left - 0.12)]
            rows = np.flatnonzero(bucket == b)
            for i in range(0, len(rows), 256):
                ids = rows[i : i + 256]
                body[ids, :108], parts[ids] = block(
                    x, left, notes[ids], active, kernels, calibration
                )
                body[ids, 108:] = transient(x, left, notes[ids] + [0.0, 0.0, cents / 100])
    return body, parts


def regions(meta, seconds):
    """Every scored row retains all possible first-hop graph and timing neighbors."""
    t = meta[:, 0]
    for b in np.unique(t // seconds):
        a, end = np.searchsorted(t, [b * seconds, (b + 1) * seconds])
        # Include the 64 nearest starts on either side and the 32 nearest
        # starts to even the latest release. Keep all ties at both edges.
        lo = max(0, min(a - 64, np.searchsorted(t, t[a] - 2.5)))
        hi = min(
            len(t),
            max(
                end + 64,
                np.searchsorted(t, t[end - 1] + 2.5),
                np.searchsorted(t, meta[a:end, 1].max(), side="right") + 32,
            ),
        )
        lo = np.searchsorted(t, t[lo])
        hi = np.searchsorted(t, t[hi - 1], side="right")
        yield slice(lo, hi), slice(a - lo, end - lo)


def protect(encoded, notes, support):
    """A crowded chord can occupy every graph slot. Restore only missing directions."""
    t, end, p = notes[:, :3].T
    # Keep every selected neighbor and every original graph weight.
    extra = np.zeros((len(t), 2), int)
    affinity = np.zeros((len(t), 5, 2), np.float32)
    additions = []
    for direction in (0, 1):
        for i in np.flatnonzero(encoded.affinity[:, direction].sum(axis=1) == 0):
            limits = (0.065, 2.5) if direction else (-2.5, -0.065)
            lo, hi = np.searchsorted(t, t[i] + np.array(limits))
            j = np.arange(lo, hi)
            dt = abs(t[j] - t[i])
            gap = abs(t[j] - end[i]) if direction else abs(t[i] - end[j])
            # Same continuation kernel as the graph fit. Only a separate
            # predecessor or successor can fill a vacant direction.
            score = np.exp(-4.5 * gap - 0.8 * dt - abs(p[j] - p[i]) / 6.5) * support[j].clip(
                0.025, 1
            )
            score[(dt <= 0.065) | (dt >= 2.5)] = 0
            if len(j) and score.max() >= 0.025:
                k = score.argmax()
                extra[i, direction] = j[k]
                affinity[i, direction, direction] = score[k] / (0.12 + score[k])
                additions.append((int(i), int(j[k]), direction))
    return replace(
        encoded,
        neighbors=np.column_stack([encoded.neighbors, extra]),
        affinity=np.concatenate([encoded.affinity, affinity], axis=2),
    ), additions


@torch.inference_mode()
def classify(obs, model, using_audio):
    stats, nets = model
    encoded, added = protect(graph.encode(obs, using_audio), obs.meta, obs.support)
    x = graph.tensors(encoded, stats)
    out = []
    for net in nets:
        first, second, _, _ = net(*x)
        score = torch.sigmoid(first) * x[3]
        out.append(torch.stack([score, score * torch.sigmoid(second)], dim=2))
    return torch.stack(out).mean(0).numpy(), added


def classify_movement(obs, model, mono, seconds):
    chunks = []
    extra = []
    for region, take in regions(obs.meta, seconds):
        part = Observations(**{k: getattr(obs, k)[region] for k in vars(obs)})
        d, previous = classify(part, model.detector, False)
        a, added = classify(part, model.acoustic, True)
        timed = timing.predict(part, model.timing)
        extended = assign(part, d, a, timed, mono)
        # No head sees a clipped neighborhood at the ownership boundary.
        chunks.append(
            replace(extended, **{k: v[take] for k, v in vars(extended).items() if k != "mono"})
        )
        for kind, links in (("detector", previous), ("acoustic", added)):
            extra.extend(
                [kind, i + int(region.start), j + int(region.start), direction]
                for i, j, direction in links
                if take.start <= i < take.stop
            )
    return join(chunks, mono), extra


def proposals(blocks, path, model, mono, seconds, cents):
    # The first-stage priors use up to 15 seconds of context. Reassemble all
    # owned candidates before building any of the cross-proposal graphs.
    trace = Trace(blocks, mono)
    chunks = []
    for left, right, subset in pool.windows(blocks, seconds, 21):
        group = pool.reduce(subset, model.prior, mono)
        if group is None:
            continue
        take = (group.meta[:, 0] >= left) & (group.meta[:, 0] < right)
        trace.add(subset, left, right, 21, model.prior)
        chunks.append({k: v[take] for k, v in vars(group).items()})
    if not chunks:
        return join([], mono), trace, []
    g = pool.Group(**{k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]})
    del chunks
    trace.verify(g.meta)
    body, section = physical(path, g.meta[:, :3], mono, model.bank, cents)
    attrs = {f.name: getattr(g, f.name) for f in fields(Observations) if hasattr(g, f.name)}
    obs = Observations(**attrs, body=body, section=section, motion=pool.neighborhood(g))
    result, extra = classify_movement(obs, model, mono, seconds)
    return result, trace, extra
