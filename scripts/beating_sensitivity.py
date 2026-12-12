"""Perturb only the held-out waveform measurements. Keep labels and fits fixed."""

import argparse
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.special import expit

from experiments.beating import measure
from experiments.provenance import begin_run, verify_run

from .beating_grade import count, data, features, fit, relative
from .beating_observe import development
from .chamber_data import waveform
from .duet_data import dump


def separate(notes):
    """Partition candidates into non-overlapping lists to hide competing pitches."""
    ends = []
    lines = []
    for j in np.argsort(notes[:, 0], kind="stable"):
        a, b, _ = notes[j]
        index = next((k for k, end in enumerate(ends) if end <= a), len(ends))
        if index == len(ends):
            lines.append([])
            ends.append(0)
        lines[index].append(j)
        ends[index] = b
    return lines


def perturb(job):
    path, source = job
    with np.load(source) as d:
        notes = d["notes"]
        hidden = np.empty_like(d["x"])
    for line in separate(notes):
        hidden[line] = measure(path, notes[line])
    result = {"hidden": hidden}
    info = sf.info(path)
    for name, offset in (("early", -0.025), ("late", 0.025)):
        shifted = notes.copy()
        dt = np.clip(notes[:, 0] + offset, 0, (info.frames - 1) / info.samplerate) - notes[:, 0]
        shifted[:, :2] += dt[:, None]
        result[name] = measure(path, shifted)
    fixed = notes.copy()
    fixed[:, 1] = fixed[:, 0] + 0.20
    result["fixed_contact"] = measure(path, fixed)
    return result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(obs, seal, calibration, cal_seal, out, workers):
    files = verify_run(Path.cwd(), obs, seal)
    verify_run(Path.cwd(), calibration, cal_seal)
    jobs = [(waveform(r), obs / (r["files"][0]["sha256"] + ".npz")) for r in development()]
    spec = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            Path("scripts/beating_grade.py"),
            calibration / "seal.json",
            calibration / "predictions.npz",
            obs / "seal.json",
            *files,
            *(job[0] for job in jobs),
            *Path("experiments/beating").glob("*.py"),
        ],
        outputs=[out / name for name in ("scores.json", "predictions.npz", "resources.json")],
        settings={
            "workers": workers,
            "observations": seal,
            "calibration": cal_seal,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        rows, peak = zip(*pool.map(perturb, jobs), strict=True)
    panel = data(obs)
    original = features(panel)
    coarse = original["local"]
    alternatives = {k: relative(np.concatenate([r[k] for r in rows]), panel.key) for k in rows[0]}
    alternatives["original"] = original["wave"]
    stats, archive = {}, {}
    with np.load(calibration / "predictions.npz") as saved:
        for method in ("wave", "both"):
            x = original[method]
            for task, y in (("unison", panel.unison), ("missing", panel.missing)):
                name = f"{task}_{method}"
                observed, threshold = saved[name].T
                stats[name] = {}
                for key, z in alternatives.items():
                    test = z if method == "wave" else np.c_[coarse, z]
                    prediction = np.zeros(len(y))
                    for group in np.unique(panel.work):
                        mask = group == panel.work
                        w = fit(x[~mask], y[~mask], panel.work[~mask])
                        prediction[mask] = expit(test[mask] @ w[:-1] + w[-1])
                    if key == "original" and not np.allclose(
                        prediction, observed, rtol=0, atol=1e-8
                    ):
                        raise ValueError("Held-out calibration changed")
                    stats[name][key] = count(y, prediction, threshold)
                    archive[name + "_" + key] = prediction
                    print(name, key, round(stats[name][key]["ap"], 4), flush=True)
    dump(out / "scores.json", stats)
    np.savez_compressed(out / "predictions.npz", **archive)
    dump(
        out / "resources.json", {"seconds": time.monotonic() - start, "peak_worker_kib": max(peak)}
    )
    digest = spec.seal()
    verify_run(Path.cwd(), out, digest)
    print("Sensitivity seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("feature_seal")
    p.add_argument("calibration", type=Path)
    p.add_argument("calibration_seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = p.parse_args()
    run(
        args.observations,
        args.feature_seal,
        args.calibration,
        args.calibration_seal,
        args.out,
        args.workers,
    )
