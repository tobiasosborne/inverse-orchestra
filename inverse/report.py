"""Audit objective monotonicity, PCM/FFT errors and mixer holdouts."""

import json

import numpy as np

from .analysis import OUT
from .tracks import SESSIONS


def read(file):
    return json.loads(file.read_text())


def summarize():
    items = []
    allblocks = []
    for i in "12345":
        folder = OUT / i
        master = read(folder / "master.json")
        chain = read(folder / "concert.json")
        j = int(np.argmin(chain["combined"]))
        assert chain["fractions"][j] == chain["wet"]
        metrics = {
            k: [a["time_nmse"], a["fourier_nmse"], a["combined"]]
            for k, a in master["metrics"].items()
        }
        metrics["console"] = [*chain["losses"][j], chain["combined"][j]]
        first = read(folder / "loop.json")["windows"]
        allblocks.extend(first)
        layers = [read(folder / "detail.json")] + [
            read(folder / x["path"] / "detail.json")
            for x in read(folder / "pursuit.json")
            if x["accepted"]
        ]
        curves = [row[k] for row in first for k in ("edited", "fixed")] + [
            row["losses"] for stage in layers for row in stage["records"]
        ]
        for curve in curves:
            assert np.isfinite(curve).all() and (np.diff(np.array(curve)[:, 0]) < 0).all()
        counts = read(folder / "search.json")
        items.append(
            {
                "movement": i,
                "samples": master["frames"],
                "seconds": master["frames"] / master["rate"],
                "energy": master["energy"],
                "metrics": metrics,
                "wet": chain["wet"],
                "oscillator_controls": read(folder / "verified.json")["complex_coefficients"],
                "accepted_steps": sum(len(v) - 1 for v in curves),
                "detail_by_pass": [s["tones"] for s in layers],
                "note_proposals": {k: v for k, v in counts.items() if isinstance(v, int)},
            }
        )
    energy = [a["energy"] for a in items]
    pooled = {
        k: np.average([a["metrics"][k] for a in items], weights=energy, axis=0).tolist()
        for k in items[0]["metrics"]
    }
    mix = {}
    for folder in sorted(p for p in SESSIONS.iterdir() if p.is_dir()):
        ex = read(folder / "performance-experiment.json")
        control = read(folder / "recovery.json")
        mix[folder.name] = {
            "strip_count": len(read(folder / "tracks.json")["names"]),
            "holdout": {k: r["test"][0] for k, r in ex.items()},
            "positive_control": [
                control["input"][0],
                control["faders"]["measured"][0],
                control["chain"]["measured"][0],
            ],
        }
    out = {
        "legend": ["sample_nmse", "fft_magnitude_nmse", "combined"],
        "pooled": pooled,
        "movements": items,
        "total_frames": sum(p["samples"] for p in items),
        "total_complex_controls": sum(p["oscillator_controls"] for p in items),
        "accepted_steps": sum(p["accepted_steps"] for p in items),
        "edited_wins": sum(b["choice"] == "edited" for b in allblocks),
        "blocks": len(allblocks),
        "studio": mix,
    }
    (OUT / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("movements", "studio")}, indent=2))
    print("movement results", [(t["movement"], t["metrics"]["console"], t["wet"]) for t in items])
    print("detail", np.sum([t["detail_by_pass"] for t in items], axis=0))
    print(
        "pooled SNR",
        -10 * np.log10(pooled["console"][0]),
        "reduction",
        1 - pooled["console"][2] / pooled["initial"][2],
    )
    print("mix ctrl", np.median([rec["positive_control"] for rec in mix.values()], axis=0))


if __name__ == "__main__":
    summarize()
