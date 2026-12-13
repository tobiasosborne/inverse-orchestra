"""Exploratory onset and overtone tests on the unchanged phase-fit development panel."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.conductor import Clock
from experiments.phase_fit import METRICS, Components, Source, fit
from experiments.phase_fit.events import DEFAULT, PITCHES, SHIFT, Reader
from experiments.provenance import begin_run, verify_run
from experiments.revision.calibration import Decision, apply, learn, offered
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .phase_fit_edit import SIDES, common, data
from .phase_fit_measure import CROSSFIT, GRID, LEDGERS, RAW, ROSTER, _attack, panel, pinned
from .revision_crossfit import checked_models

FOLDER = Path("runs/phase-fit/onset")
FEATURES = FOLDER / "features"
FOLDS = FOLDER / "folds"
OUTPUT = Path("outputs/phase-fit/onset")
GRID_SEAL = "7fe6b3ee51b63e9270a7a9d6b7d074851ec4da6101e20867f95a98afddae3916"
RAW_SEAL = "7cf60b8ad5929b91cda365bcea5692e8be5325bfde76e809991f4141604c0e7f"
GRADE_SEAL = "3f4ed8ca54485c69c703f043ec75f4dbcca05f64312738a55bc7091c72c24da7"
ARMS = (
    "detector",
    "signed",
    "complex",
    "magnitude",
    "blind",
    "post",
    "overtone",
    "renewal",
    "shift",
)
RATE = DEFAULT.rate
LEAD = round(0.004 * RATE) + DEFAULT.size
FAMILIES = ("all", "extra")


def remove(forecast, columns):
    """Silence a group of partials without refitting any frequencies or levels."""

    def masked(part):
        value = part.coefficients.copy()
        value[forecast.neighbors :, columns] = 0
        return replace(part, coefficients=value)

    return replace(
        forecast, coherent=masked(forecast.coherent), independent=masked(forecast.independent)
    )


def continue_at(previous, current, seconds):
    """Keep the current background and extrapolate the preceding candidate chirps."""

    def project(p, q):
        old = slice(previous.neighbors, None)
        f = p.frequency[old]
        b = p.slope[old]
        values = p.coefficients[old]
        if values.shape != q.coefficients[current.neighbors :].shape:
            raise ValueError("Incompatible hypotheses")
        h = np.arange(1, values.shape[1] + 1)
        rotation = np.exp(2j * np.pi * (f * seconds + 0.5 * b * seconds**2)[:, None] * h)
        keep = slice(current.neighbors)
        return Components(
            np.r_[q.frequency[keep], f + seconds * b],
            np.r_[q.slope[keep], b],
            np.vstack([q.coefficients[keep], values * rotation]),
        )

    return replace(
        current,
        coherent=project(previous.coherent, current.coherent),
        independent=project(previous.independent, current.independent),
    )


def pair(reader, n, shift=False):
    """Two independent guarded blocks. The decision does not search for an onset."""
    t = round(n.start * RATE)
    length = len(reader.y)
    if t < LEAD or t + LEAD > length:
        return np.zeros((len(METRICS), 15))
    options = [
        Source.from_note(replace(n, pitch=n.pitch + d), reader.players) for d in (0, -1, 1, -12, 12)
    ]
    other = t
    if shift:
        start = (length // 2 if reader.opening else 0) + LEAD
        span = length // 2 - 2 * LEAD
        other = start + (t - start + round(0.381966 * span)) % span
        if abs(other - t) < 2 * LEAD:
            raise ValueError("Invalid shifted control")

    def blocks(offset):
        i = other + offset
        if (reader.opening and i < 0.35 * length) or (
            not reader.opening and i + DEFAULT.size > 0.65 * length
        ):
            raise ValueError("Profile overlaps observation")
        a, b, x = DEFAULT.split(reader.y[i : i + DEFAULT.size])
        context = reader.neighbors(t + offset, (n.source,))
        # A same-pitch continuation is tested explicitly, never subtracted.
        background = tuple(s for s in context if s.pitch != n.pitch)
        return fit(a, b, options, background), x

    before, pre = blocks(-LEAD)
    after, post = blocks(LEAD - DEFAULT.size)
    old = before.evaluate(pre).gains
    now = after.evaluate(post).gains
    odd = now - remove(after, slice(0, None, 2)).evaluate(post).gains
    fundamental = now - remove(after, 0).evaluate(post).gains
    earlier_odd = old - remove(before, slice(0, None, 2)).evaluate(pre).gains
    crossed = continue_at(before, after, (2 * LEAD - DEFAULT.size) / RATE).evaluate(post).gains
    near = now[1:3].max(axis=0)
    return np.column_stack(
        [
            now[0],
            near,
            now[0] - near,
            now[0] - now[3],
            now[0] - now[4],
            odd[0],
            odd[3],
            odd[4],
            fundamental[0],
            now[0] - odd[0],
            old[0],
            now[0] - old[0],
            odd[0] - earlier_odd[0],
            crossed[0],
            now[0] - crossed[0],
        ]
    )


def grid_odd(y, prior):
    """Use exactly the first inventory's target cells and trained candidates."""
    offers = tuple(Source(k) for k in PITCHES)
    result = []
    for i, expected in zip(prior["starts"], prior["center"], strict=True):
        a, b, x = DEFAULT.split(y[i + SHIFT : i + SHIFT + DEFAULT.size])
        base = fit(a, b, offers)
        full = base.evaluate(x).gains
        if not np.allclose(full, expected, rtol=1e-10, atol=1e-10):
            raise ValueError("Cannot reproduce first inventory")
        result.append(full - remove(base, slice(0, None, 2)).evaluate(x).gains)
    return np.array(result)


def design(prior, table, method):
    if method == "detector":
        return prior
    index = METRICS.index(method) if method in METRICS else 0
    z = table[:, index] if method != "shift" else table[:, -1]
    if method == "post":
        z = z[:, :5]
    if method == "overtone":
        z = z[:, :10]
    if method == "renewal":
        z = np.column_stack([z[:, :5], z[:, 10:]])
    return np.column_stack([prior, np.arcsinh(z / 0.02)])


def measure_file(job):
    from experiments.chamber.listening import PASSES, Listening
    from experiments.revision.detection import propose

    key, wav, folder, grid, raw = job
    y, rate = sf.read(wav, dtype="float32")
    if rate != RATE:
        raise ValueError("Invalid sample rate")
    with np.load(grid / "grid.npz", allow_pickle=False) as g:
        odd = grid_odd(y, g)
    listener = Listening()
    observations = listener.read(wav, key)
    views = [listener.views.load(v, key) for v in PASSES]
    seats = json.loads(ROSTER.read_text())[key]
    primary = propose(observations, views, seats, 0.0).primary
    folder.mkdir(parents=True)
    np.save(folder / "odd.npy", odd, allow_pickle=False)
    for side in SIDES:
        obs, _, _ = data(raw, side)
        reader = Reader(y, primary, opening=side == "late")
        events = list(map(_attack, obs))
        values = np.array([np.vstack([pair(reader, n), pair(reader, n, True)[0]]) for n in events])
        if not np.isfinite(values).all():
            raise ValueError("Invalid features")
        np.save(folder / (side + ".npy"), values, allow_pickle=False)
    print(key[:9], len(odd), flush=True)


def fit_work(job):
    from .chamber_data import DEVELOPMENT
    from .chamber_reference import load_reference
    from .revision_train import labels

    keys, rows, path, raw, folder = job
    trains = []
    for r in rows:
        k = r["files"][0]["sha256"]
        if k in keys:
            raise ValueError("Cross-work leak")
        meta, prior, _ = data(raw / k, "late")
        signals = np.load(path / k / "late.npy", allow_pickle=False)
        y = labels(meta, load_reference(r, DEVELOPMENT, shift_controls=False).attacks)
        trains.append((prior, signals, y, [n["source"] < 0 for n in meta]))
    x, table, y, extra = map(np.concatenate, zip(*trains, strict=True))
    arrays = {}
    for family, ids in (("all", np.ones(len(y), bool)), ("extra", extra)):
        for k in ARMS:
            model = learn(design(x[ids], table[ids], k), y[ids], k)
            for attr in ("weights", "center", "scale"):
                arrays[f"{family}_{k}_{attr}"] = getattr(model, attr)
    folder.mkdir(parents=True)
    np.savez_compressed(folder / "fits.npz", **arrays)
    return {
        "targets": keys,
        "training": [r["files"][0]["sha256"] for r in rows],
        "rows": len(y),
        "supplemental": int(sum(extra)),
    }


def predict(job):
    from scipy.special import expit

    key, raw, features, model, dest = job
    ledger = LEDGERS / key
    score = Score.load(ledger / "unisons/ledger.json")
    clock = Clock.from_dict(
        json.loads((ledger / "attempt.json").read_text())["clocks"]["chamber"]["selected"]
    )
    report = {}
    with np.load(model / "fits.npz", allow_pickle=False) as coef:
        for side in SIDES:
            meta, prior, _ = data(raw, side)
            notes = list(map(_attack, meta))
            table = np.load(features / (side + ".npy"), allow_pickle=False)
            options, _ = offered(score, notes)
            seen = {(): {"path": "base"}}
            count = round(len(options) * 0.20)
            report[side] = {}
            for family in FAMILIES:
                eligible = [j for j in options if family == "all" or notes[j].source < 0]
                if len(eligible) < count:
                    raise ValueError("Insufficient proposals")
                entries = {}
                for method in ARMS:
                    tag = family + "_" + method
                    z = design(prior, table, method)[eligible]
                    w = coef[tag + "_weights"]
                    standardized = ((z - coef[tag + "_center"]) / coef[tag + "_scale"]).clip(-5, 5)
                    scores = expit(standardized @ w[1:] + w[0])
                    ids = tuple(
                        sorted(eligible[j] for j in np.argsort(-scores, kind="stable")[:count])
                    )
                    if ids not in seen:
                        path = side + "-" + tag
                        try:
                            update = apply(score, notes, Decision(ids, ()), clock)
                            edition(update, dest / path)
                            seen[ids] = {"path": path}
                        except Exception as exc:  # noqa: BLE001 - mark failure for empty grading
                            seen[ids] = {"path": path, "failure": str(exc)}
                    entries[method] = {**seen[ids], "add": ids, "scores": scores.tolist()}
                report[side][family] = {"offer": eligible, "choices": entries}
    dump(dest / "report.json", report)
    print(key[:9], flush=True)


def grade_file(job):
    from .chamber_data import DEVELOPMENT
    from .chamber_reference import load_reference
    from .phase_fit_grade import grid_labels, grid_summary, score_at

    r, prev, folder, features, grid_root, raw_root = job
    key = r["files"][0]["sha256"]
    ref = load_reference(r, DEVELOPMENT, shift_controls=True)
    records = json.loads((folder / "report.json").read_text())
    with np.load(grid_root / "predictions" / key / "grid.npz", allow_pickle=False) as g:
        grid = (
            *grid_labels(g["starts"], ref.attacks),
            {"odd": np.load(features / "odd.npy", allow_pickle=False), "full": g["center"]},
        )
    result = {"key": key, "work": r["work"], "failures": [], "grid": grid_summary([grid])}
    cut = json.loads((raw_root / "predictions" / key / "late.json").read_text())["cut"]
    for side in SIDES:
        baseline = prev[side]
        if sorted(records[side]["all"]["choices"]["detector"]["add"]) != sorted(
            baseline["actions"]["detector"]["add"]
        ):
            raise ValueError("Detector control changed")
        done = {"base": baseline["scores"]["base"]}
        effect = dict(zip(baseline["offer"], baseline["offered_true"], strict=True))
        result[side] = {}
        for family in FAMILIES:
            group = records[side][family]
            for trial in group["choices"].values():
                name = trial["path"]
                if name not in done:
                    if "failure" in trial:
                        result["failures"].append(name)
                    done[name] = score_at(None if "failure" in trial else folder / name, ref, cut)
                trial["metrics"] = done[name]
            group["true"] = [effect[j] for j in group["offer"]]
            result[side][family] = group
    return result, grid


def aggregate(clips, side, family):
    from sklearn.metrics import average_precision_score

    from .phase_fit_grade import clustered_ap
    from .revision_grade import contrast, summarize

    sets = [c[side][family] for c in clips]
    labels = np.concatenate([x["true"] for x in sets])
    names = np.concatenate([[c["work"]] * len(c[side][family]["offer"]) for c in clips])
    rows = [
        {
            "work": c["work"],
            "scores": {k: x["metrics"] for k, x in c[side][family]["choices"].items()},
        }
        for c in clips
    ]
    fields = [
        side + "_pitch100",
        side + "_section100",
        "nominal_absolute_section_onset",
        "nominal_absolute_section_span",
    ]
    ranks = {k: np.concatenate([x["choices"][k]["scores"] for x in sets]) for k in ARMS}
    boot = clustered_ap(labels, ranks, names)
    values = {}
    for k in ARMS:
        selected = [set(x["choices"][k]["add"]) for x in sets]
        common = sum(
            len(a.intersection(x["choices"]["signed"]["add"]))
            for a, x in zip(selected, sets, strict=True)
        )
        values[k] = {
            "ap": average_precision_score(labels, ranks[k]),
            "signed_minus_ap": np.nanquantile(boot["signed"] - boot[k], [0.025, 0.975]).tolist(),
            "shared": common,
            "count": sum(map(len, selected)),
            "metrics": {j: summarize(rows, k, j) for j in fields},
        }
    for k, r in values.items():
        r["signed_minus"] = {
            j: contrast(values["signed"]["metrics"][j], r["metrics"][j]) for j in fields
        }
    return {"size": len(labels), "true": sum(labels), "ranking": values}


def measure(args):
    estimates = verify_run(Path.cwd(), args.raw, args.raw_seal)
    grid = verify_run(Path.cwd(), args.grid, args.grid_seal)
    spec = json.loads((args.raw / "freeze.json").read_text())
    audio = panel()
    inputs = [
        *common(),
        Path("scripts/phase_fit_onset.py"),
        *map(Path, spec["inputs"]),
        *map(Path, estimates),
        *map(Path, grid),
        args.raw / "seal.json",
        args.grid / "seal.json",
    ]
    jobs = [
        (
            k,
            w,
            args.features / "predictions" / k,
            args.grid / "predictions" / k,
            args.raw / "predictions" / k,
        )
        for k, w in audio.items()
    ]
    outputs = [j[2] / name for j in jobs for name in ("early.npy", "late.npy", "odd.npy")]
    return args.features, inputs, jobs, outputs, measure_file


def train(args):
    from .chamber_data import DEVELOPMENT, panels, reference_files
    from .revision_train import folds

    estimates = verify_run(Path.cwd(), args.features, args.seal)
    raw = verify_run(Path.cwd(), args.raw, args.raw_seal)
    rows = panels()["dev"]
    inputs = [
        *common(),
        Path("scripts/phase_fit_onset.py"),
        Path("scripts/revision_train.py"),
        Path("scripts/chamber_reference.py"),
        *map(Path, estimates),
        *map(Path, raw),
        args.features / "seal.json",
        args.raw / "seal.json",
        *(p for r in rows for p in reference_files(r, DEVELOPMENT)),
    ]
    jobs = [
        (
            keys,
            t,
            args.features / "predictions",
            args.raw / "predictions",
            args.folds / "models" / keys[0],
        )
        for keys, t in folds(rows)
    ]
    outputs = [args.folds / "folds.json", *(j[-1] / "fits.npz" for j in jobs)]
    return args.folds, inputs, jobs, outputs, fit_work


def write(args):
    assigned, models = checked_models(args.folds, args.seal)
    feature_seal = json.loads((args.folds / "freeze.json").read_text())["settings"]["previous"]
    signals = verify_run(Path.cwd(), args.features, feature_seal)
    raw = verify_run(Path.cwd(), args.raw, args.raw_seal)
    old = pinned(
        CROSSFIT,
        [
            LEDGERS / k / name
            for k in assigned
            for name in ("attempt.json", "unisons/ledger.json", "unisons/concert.musicxml")
        ],
    )
    inputs = [
        *common(),
        Path("scripts/phase_fit_onset.py"),
        Path("scripts/revision_crossfit.py"),
        *models,
        *map(Path, signals),
        *map(Path, raw),
        *old,
        args.folds / "seal.json",
        args.features / "seal.json",
        args.raw / "seal.json",
        Path("orchestra/notation.py"),
        Path("experiments/chamber/length.py"),
        Path("experiments/conductor/clock.py"),
        *(
            Path("symphony") / (n + ".py")
            for n in ("chamber", "placement", "quantize", "desks", "transcribe")
        ),
    ]
    for folder in ("symphony/engraving", "symphony/expression"):
        inputs.extend(sorted(Path(folder).glob("*.py")))
    jobs = [
        (
            k,
            args.raw / "predictions" / k,
            args.features / "predictions" / k,
            args.folds / "models" / g,
            args.output / "predictions" / k,
        )
        for k, g in assigned.items()
    ]
    return args.output, inputs, jobs, [j[-1] / "report.json" for j in jobs], predict


def grade(args):
    from .chamber_data import DEVELOPMENT, panels, reference_files
    from .phase_fit_grade import DEST

    predictions = verify_run(Path.cwd(), args.output, args.seal)
    source = verify_run(Path.cwd(), args.grid, args.grid_seal)
    raw = verify_run(Path.cwd(), args.raw, args.raw_seal)
    earlier = verify_run(Path.cwd(), DEST, args.first_grade)
    first = json.loads((DEST / "report.json").read_text())
    clips = {c["key"]: c for c in first["clips"]}
    rows = panels()["dev"]
    inputs = [
        *common(),
        *map(Path, predictions),
        *map(Path, source),
        *map(Path, earlier),
        *map(Path, raw),
        args.output / "seal.json",
        DEST / "seal.json",
        *(
            Path("scripts") / (s + ".py")
            for s in (
                "phase_fit_grade",
                "phase_fit_onset",
                "revision_grade",
                "revision_summary",
                "chamber_reference",
                "chamber_metrics",
                "beethoven_grade",
            )
        ),
        *(p for r in rows for p in reference_files(r, DEVELOPMENT)),
    ]
    jobs = []
    for row in rows:
        k = row["files"][0]["sha256"]
        previous = clips[k]
        retained = {
            s: {
                "scores": {"base": previous[s]["scores"]["base"]},
                "actions": {"detector": previous[s]["actions"]["detector"]},
                "offer": previous[s]["offer"],
                "offered_true": previous[s]["offered_true"],
            }
            for s in SIDES
        }
        inputs.append(args.features / "predictions" / k / "odd.npy")
        jobs.append(
            (
                row,
                retained,
                args.output / "predictions" / k,
                args.features / "predictions" / k,
                args.grid,
                args.raw,
            )
        )
    return args.grade, inputs, jobs, [args.grade / "report.json"], grade_file


def run(args):
    dest, inputs, jobs, outputs, fn = {
        "measure": measure,
        "train": train,
        "write": write,
        "grade": grade,
    }[args.stage](args)
    intent = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=outputs,
        output_dirs=[dest / "predictions"] if args.stage in ("measure", "write") else [],
        settings={
            "stage": args.stage,
            "previous": args.seal,
            "grid": args.grid_seal,
            "raw": args.raw_seal,
            "arms": ARMS,
            "families": FAMILIES,
            "budget": 0.20,
            "primary": "all signed",
            "scope": "post-grade development",
        },
    )
    with ProcessPoolExecutor(args.workers) as pool:
        result = list(pool.map(fn, jobs))
    if args.stage == "train":
        dump(dest / "folds.json", result)
    if args.stage == "grade":
        from .phase_fit_grade import grid_summary

        clips, blocks = zip(*result, strict=True)
        summary = {side: {f: aggregate(clips, side, f) for f in FAMILIES} for side in SIDES}
        dump(dest / "report.json", {"clips": clips, "grid": grid_summary(blocks), **summary})
    h = intent.seal()
    verify_run(Path.cwd(), dest, h)
    print(args.stage, h, flush=True)
    if args.stage == "grade":
        for side in SIDES:
            for family in FAMILIES:
                entry = summary[side][family]
                for k, r in entry["ranking"].items():
                    print(
                        side,
                        family,
                        k,
                        round(r["ap"], 4),
                        r["shared"],
                        *[round(100 * v["macro"], 3) for v in r["metrics"].values()],
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "train", "write", "grade"))
    parser.add_argument("--seal", help="SHA-256 of previous stage's seal.json")
    parser.add_argument("--grid-seal", default=GRID_SEAL)
    parser.add_argument("--first-grade", default=GRADE_SEAL)
    parser.add_argument("--raw-seal", default=RAW_SEAL)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    for k, p in (
        ("features", FEATURES),
        ("folds", FOLDS),
        ("output", OUTPUT),
        ("grade", OUTPUT / "grade"),
        ("grid", GRID),
        ("raw", RAW),
    ):
        parser.add_argument("--" + k, type=Path, default=p)
    args = parser.parse_args()
    if args.stage != "measure" and not args.seal:
        parser.error("--seal is required after measurement")
    run(args)
