"""Post-grade development. Add divisi and unisons to a frozen SATB reader."""

import argparse
import csv
import json
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter

from experiments.choir_read import ROLES
from experiments.choir_read.decode import choose, distinct, signals
from experiments.choir_read.infer import PRIMARY, open_config, reader, same_budget, unwrap
from experiments.provenance import begin_run, verify_run
from experiments.sections.views import Views
from experiments.singing import FPS, PITCH_MIN

from .choir_read_data import DATASETS
from .choir_read_forecast import CAL, DEST, DIGEST, read_parts
from .choir_read_round import HELD
from .choir_read_views import LOCAL, registered
from .duet_data import dump

PREVIOUS = {
    DEST: "2da89ba9a94a058b42f17acf39db8b8d3cd3a0ffd39c11057a193ac500efdb42",
    HELD: "e8409b2f03dfd54a9991152ec68c58d6776e5abe9072b2f6ee60ee5f79f8ef73",
}
OUTPUT = Path("outputs/choir-read/development")
CUT = 0.30
MEMBERS = ("reassign", "share", "divide", "combined")


@lru_cache(maxsize=18)
def allocations(n, share):
    """High to low, with no more than two pitches on a staff or two roles per pitch."""
    if not 0 <= n <= 8:
        raise ValueError("Invalid pitch count")
    rows = []
    if n <= 4:
        for size in range(n, min(4, 2 * n) + 1 if share else n + 1):
            for slots in combinations(range(4), size):
                for notes in combinations_with_replacement(range(n), size):
                    if len(set(notes)) != n or any(notes.count(j) > 2 for j in notes):
                        continue
                    if any(
                        notes[j] == notes[j - 1] and slots[j] != slots[j - 1] + 1
                        for j in range(1, size)
                    ):
                        continue
                    assignment = np.zeros((4, n), bool)
                    for i, j in zip(slots, notes, strict=True):
                        assignment[i, j] = True
                    rows.append(assignment)
    else:
        for doubled in combinations(range(4), n - 4):
            pair = np.repeat(np.arange(4), [1 + int(i in doubled) for i in range(4)])
            rows.append(pair[:, None] == np.arange(4))
        rows = [x.T for x in rows]
    return np.stack(rows)


def allocate(active, roles, share):
    """Decode consecutive chord runs with a continuity cost on each section center."""
    size = active.sum(0)
    context = gaussian_filter1d(np.minimum(1.0, size / 3), 0.7 * FPS)
    starts = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(active, axis=1), axis=0))]
    stops = np.r_[starts[1:], len(size)]
    records = []
    centers = np.array([70, 63, 56, 48])
    prior = np.zeros((1, 4))
    scores = np.zeros(1)
    for a, b in zip(starts, stops, strict=True):
        keys = np.flatnonzero(active[:, a])[::-1]
        options = allocations(len(keys), share)
        midi = keys + PITCH_MIN
        sounding = options.any(2)
        mean = (options @ midi) / options.sum(2).clip(min=1)
        joint = roles[:, :, a:b].mean(2)
        prob = joint[:, keys + 1]
        reg = -0.5 * ((midi - centers[:, None]) / 6.7) ** 2
        support = 0.60 * np.log((prob + 0.02) / (prob.max(0) + 0.02)) + 0.85 * reg
        emission = np.sum(options * support[None], axis=(1, 2))
        emission += (~sounding) @ (0.35 * np.log((joint[:, 0] + 0.08) / 1.08))
        # A soft occupancy incentive only where several lines have been sounding.
        emission += (options.sum((1, 2)) - len(keys)) * (2.25 * context[a:b].mean() - 1.35)
        prev, now = prior[:, None, :], mean[None, :, :]
        cost = np.where((prev > 0) & (now > 0), 0.7 + 0.08 * abs(prev - now), 1.2)
        paths = scores[:, None] - np.sum(np.where(prev == now, 0.0, cost), axis=2)
        records.append((a, b, keys, options, paths.argmax(axis=0)))
        scores = paths.max(0) + emission * min(3, np.sqrt(b - a))
        prior = mean
    state = scores.argmax()
    result = np.zeros((4, *active.shape), bool)
    for a, b, keys, options, back in reversed(records):
        result[:, keys, a:b] = options[state, :, :, None]
        state = back[state]
    if not np.array_equal(result.any(0), active):
        raise ValueError("Pitch set changed")
    return result


def grow(raw, original, posterior):
    base = distinct(raw)
    if not np.array_equal(choose(base, CUT), original):
        raise ValueError("Could not reproduce the first primary")
    count = original.sum(0)
    nearby = gaussian_filter1d((count > 0).astype(float), 1.25 * FPS)
    chorus = gaussian_filter1d(np.clip((count - 1) / 2, 0, 1), 0.55 * FPS)
    cutoff = CUT * (1.25 - 0.42 * nearby - 0.35 * chorus)
    smooth = gaussian_filter1d(raw, 1.12, axis=-1, mode="nearest")
    peak = maximum_filter1d(smooth, 3, axis=0, mode="constant")
    value = smooth * np.clip(0.40 + 0.8 * smooth / (peak + 0.01), 0.40, 1)

    def decode(threshold):
        keep = median_filter((value >= threshold).astype(np.int8), size=(1, 5), mode="nearest") > 0
        order = np.argsort(-value * keep, axis=0, kind="stable")
        shape = np.zeros_like(keep)
        top = order[:8]
        np.put_along_axis(shape, top, np.take_along_axis(keep, top, axis=0), axis=0)
        return shape

    wide = decode(cutoff)
    return {
        "adaptive4": choose(base, cutoff),
        "budget4": same_budget(base / cutoff, wide),
        "fixed8": decode(CUT),
        "loose8": decode(0.15),
        "reassign": allocate(original, posterior, False),
        "share": allocate(original, posterior, True),
        "divide": allocate(wide, posterior, False),
        "combined": allocate(wide, posterior, True),
    }


def rows(parts):
    """Independent sounding runs in performance seconds, including duplicate pitches."""
    records = []
    for role, block in zip(ROLES, parts, strict=True):
        for pitch, x in enumerate(block, PITCH_MIN):
            start, end = np.where(np.diff(np.r_[False, x, False]))[0].reshape(-1, 2).T
            records.extend((a / FPS, b / FPS, pitch, role) for a, b in zip(start, end, strict=True))
    return sorted(records)


def originals():
    files = [Path("scripts/choir_read_coverage.py")]
    for root, h in PREVIOUS.items():
        scores = verify_run(Path.cwd(), root, h)
        files.extend([*map(Path, scores), root / "seal.json", root / "freeze.json"])
        files.extend(map(Path, json.loads((root / "freeze.json").read_text())["inputs"]))
    return files


def measure(dest, device):
    files = originals()
    config = open_config(CAL / "config.json", DIGEST)
    if config["cuts"][PRIMARY] != CUT:
        raise ValueError("Changed original threshold")
    concert = json.loads((DEST / "freeze.json").read_text())
    key = concert["settings"]["audio"]
    raw = list(map(Path, concert["inputs"]))
    (audio,) = [p for p in raw if p.suffix == ".mp3"]
    (registers,) = [p for p in raw if p.name == key + ".npz" and p.parent.name == "register"]
    targets = [dest / "held.npz", dest / "concert.npz", dest / "coverage.csv"]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=files,
        outputs=targets,
        settings={
            "stage": "post-grade development",
            "primary": "combined",
            "device": device,
            "first": PREVIOUS[DEST],
            "held": PREVIOUS[HELD],
        },
    )
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.095)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model = reader(config, device)
    x = np.load(DATASETS / "test/waves.npy", mmap_mode="r", allow_pickle=False)
    _, values = model.exercises(x)
    test = unwrap(values)
    with np.load(LOCAL / "test/views.npz", allow_pickle=False) as data:
        meter = signals(test, data["parts"], data["register"])[PRIMARY]
    with np.load(HELD / "predictions.npz", allow_pickle=False) as old:
        held = old[PRIMARY]
    studies = [grow(a, b, c) for a, b, c in zip(meter, held, test.roles, strict=True)]
    np.savez_compressed(targets[0], **{k: np.stack([v[k] for v in studies]) for k in studies[0]})
    del studies, meter, test, values
    samples, rate = sf.read(audio, dtype="float32", always_2d=True)
    total = 0.0
    for i, view in enumerate(model.listen(samples, rate), 1):
        total = total + view.pack()
    heard = unwrap(total / i)
    parts = read_parts(Views(), key, heard.keys.shape[1])
    with np.load(registers, allow_pickle=False) as observed:
        from experiments.aria.register import STEPS

        band = registered(np.stack([observed[str(s)] for s in STEPS]).astype(np.float32))
    scores = signals(heard, parts, band)[PRIMARY]
    with np.load(DEST / "predictions" / key / "evidence.npz", allow_pickle=False) as old:
        result = grow(scores, old[PRIMARY], heard.roles)
    np.savez_compressed(targets[1], **result)
    with targets[2].open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s", "concert_pitch", "section"])
        writer.writerows(rows(result["combined"]))
    h = trial.seal()
    verify_run(Path.cwd(), dest, h)
    print(
        "Development",
        h,
        "peak MiB",
        round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else 0,
    )


def assess(dest, seal):
    """Reuse the two existing grading definitions, separating pitch and role changes."""
    files = verify_run(Path.cwd(), dest, seal)
    from .choir_read_data import Stem, labels
    from .choir_read_grade import sample_set, set_metrics, split_proxy
    from .choir_read_round import target_set
    from .mahler_check import FPS as HZ
    from .mahler_check import spectrum, warp
    from .mahler_reference_proxy import midi_roll
    from .singing_proxy import compare, sample, vocal_roll

    root = dest / "grade"
    midi = Path("data/grading/5.mid")
    wav = Path("data/mahler/5.mp3")
    metadata = DATASETS / "test/cases.json"
    cases = json.loads(metadata.read_text())
    inputs = [
        dest / "seal.json",
        *map(Path, files),
        midi,
        wav,
        metadata,
        *(Stem(**s).curve for r in cases for s in r["stems"] if s),
        *(
            Path("scripts") / (p + ".py")
            for p in (
                "choir_read_coverage",
                "choir_read_grade",
                "choir_read_round",
                "choir_read_data",
                "mahler_check",
                "mahler_reference_proxy",
                "singing_proxy",
                "singing_data",
            )
        ),
    ]
    state = json.loads((DEST / "freeze.json").read_text())
    prior = DEST / "predictions" / state["settings"]["audio"] / "evidence.npz"
    inputs.extend([prior, HELD / "predictions.npz"])
    record = begin_run(
        Path.cwd(),
        root,
        inputs=inputs,
        outputs=[root / "report.json"],
        settings={"stage": "post-grade development", "forecast": seal},
    )
    index = warp(spectrum(wav), midi_roll(midi))
    truth = split_proxy(midi, root)[:, index]
    gold = vocal_roll(midi)[index]
    if not np.array_equal(gold, truth.any(0)):
        raise ValueError("Inconsistent role reference")
    n = len(gold)
    with np.load(prior) as f:
        baseline = np.stack([sample(x, n) for x in f["lines"]])
    scores = {}
    with np.load(dest / "concert.npz") as p:
        for name in ("first", *p.files):
            g = baseline if name == "first" else p[name]
            role = name in MEMBERS or name == "first"
            if role and name != "first":
                g = np.stack([sample_set(a, n, HZ) for a in g])
            y = g.any(0) if role else sample_set(g, n, HZ)
            d = set_metrics(y, gold, HZ)
            d["shift"] = compare(y, np.roll(gold, HZ * 30, axis=0))
            added = y & ~baseline.any(0)
            lost = baseline.any(0) & ~y
            d["changed"] = [int(z.sum()) for z in (added, added & gold, lost, lost & gold)]
            if role:
                d["roles"] = compare(g.reshape(-1, 128), truth.reshape(-1, 128))
                d["parts"] = {s: compare(v, w) for s, v, w in zip(ROLES, g, truth, strict=True)}
                d["shared_pitches"] = int((g.sum(0) > 1).sum())
                d["split_frames"] = int((g.sum(2) > 1).any(0).sum())
            scores[name] = d

    targets = np.stack([labels(r) for r in cases])
    y, known = target_set(targets)
    expected = np.zeros((len(cases), 4, y.shape[1], y.shape[2]), bool)
    ids = np.rint(targets).astype(int) - PITCH_MIN
    i, j, t = np.nonzero((ids >= 0) & (ids < y.shape[1]))
    expected[i, j, ids[i, j, t], t] = True
    groups = np.array([v["kind"] for v in cases])
    held = {k: {} for k in sorted(set(groups))}
    with np.load(dest / "held.npz") as p, np.load(HELD / "predictions.npz") as base:
        for k in ("first", *p.files):
            if k == "first":
                g = np.zeros_like(expected)
                roles = base["lines"]
                i, j, t = np.nonzero(roles)
                g[i, j, roles[i, j, t] - PITCH_MIN, t] = True
            else:
                g = p[k]
            active = g.any(1) if g.ndim == 4 else g
            for name, d in held.items():
                mask = (groups[:, None] == name) & known
                gold_set = y.transpose(0, 2, 1)[mask]
                metrics = compare(active.transpose(0, 2, 1)[mask], gold_set)
                if g.ndim == 4 and name not in ("independent", "orchestra"):
                    ok = (targets >= 0) & (groups[:, None, None] == name)
                    metrics["roles"] = compare(
                        g.transpose(0, 1, 3, 2)[ok], expected.transpose(0, 1, 3, 2)[ok]
                    )
                d[k] = metrics
    dump(root / "report.json", {"concert": scores, "held": held})
    h = record.seal()
    verify_run(Path.cwd(), root, h)
    print("Development grade", h)
    for k, d in scores.items():
        print(
            k,
            d["matches"],
            d["estimated"],
            *[
                round(100 * x, 2)
                for x in (
                    d["pitch_set_f1"],
                    d["multi"]["pitch_set_f1"],
                    d["nonvocal_false_alarm"],
                    d.get("roles", {}).get("pitch_set_f1", 0),
                )
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grade", help="Grade only, using the development forecast seal")
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = p.parse_args()
    if args.grade:
        assess(args.out, args.grade)
    else:
        measure(args.out, args.device)
