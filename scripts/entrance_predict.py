"""Write every elapsed-time alternative before releasing development grades."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.conductor import Clock
from experiments.entrance import analyze, transform
from experiments.provenance import begin_run, file_sha256, manifest_digest, verify_run
from scripts.entrance_inputs import INBOX, LIVE, catalog, read
from scripts.metre_rank_data import OUT as OLD
from scripts.metre_rank_data import catalog as chamber_catalog
from scripts.metre_rank_data import inputs, listen
from symphony.chamber import write_attacks
from symphony.score import Score
from symphony.transcribe import edition

DEST = Path("outputs/entrance/first")
BEATS = "5f885cee20f890b1f74acf48636a79b87e13185b40af4db20d5f64ffd9414c9a"
CHAMBER = "381b1f6f758bb99e5291bc10f70ee03f94378d4a8f516504041ac30cfc18eb6a"


def dump(path, v):
    with path.open("x") as f:
        json.dump(v, f, allow_nan=False, sort_keys=True)


def variants(seed, options, head):
    best = options[0]
    yield "original", seed
    yield "entrance", best.clock
    yield "trim", transform(seed, 1.0, head.trim, head)
    yield "scale_only", transform(seed, best.scale)
    yield "origin_only", transform(seed, 1.0, best.origin, head)
    yield "first", transform(seed, best.scale, head.trim, head)
    yield "other_rate", transform(seed, 1.0 if best.scale != 1.0 else 0.5, best.origin, head)
    yield "early", transform(seed, best.scale, best.origin - 1, head)
    contact = head.first
    if -0.99 < contact < -0.12:
        contact = round(4 * contact) / 4
    else:
        contact = best.origin
    yield "fine_pickup", transform(seed, best.scale, contact, head)
    for i, r in enumerate(options[1:3], 2):
        yield f"rank{i}", r.clock


def export(clocks, attacks, root, expected):
    versions, cache = {}, {}
    for name, c in clocks.items():
        v = c.as_dict()
        physical = manifest_digest({k: z for k, z in v.items() if k not in ("source", "score")})
        if physical not in cache:
            try:
                score, _ = write_attacks(attacks, c)
                if score.attacks != attacks:
                    raise RuntimeError("The clock changed acoustic attacks")
                if name == "original" and score != Score.load(expected):
                    raise RuntimeError("Original ledger mismatch")
                result = edition(score, root / name)
                cache[physical] = {"folder": name, "written": result["written"]}
            except (ArithmeticError, ValueError) as e:
                cache[physical] = {"failure": str(e)}
        versions[name] = cache[physical] | {"clock": v}
    return versions, len(cache), sum("failure" in v for v in cache.values())


def record(job):
    key, source, panel, folder = job
    root = folder / key
    root.mkdir()
    if panel == "live":
        d, attacks, seed = read(key, source)
        original = source[2].parent / "original/ledger.json"
    else:
        d, attacks, seed = listen(key, source[:3])
        original = source[0]
    options, signals, head = analyze(d, attacks, seed=seed)
    if panel == "live":
        clocks = dict(variants(seed, options, head))
    else:
        ranked = json.loads(source[3].read_bytes())["ranked"][0]["clock"]
        control = Clock.from_dict(ranked)
        second = analyze(d, attacks, seed=control)[0][0]
        clocks = {
            "original": seed,
            "entrance": options[0].clock,
            "ranked": control,
            "updated_rank": second.clock,
        }
    versions, num, failed = export(clocks, attacks, root, original)
    dump(
        root / "report.json",
        {
            "attacks": len(attacks),
            "signals": signals,
            "alternatives": [v.as_dict() for v in options],
            "exports": versions,
        },
    )
    return num, failed


def predict(dest, workers):
    acoustics = verify_run(Path.cwd(), INBOX, BEATS)
    live = catalog()
    chamber = chamber_catalog()
    historical = OLD / "final/seal.json"
    if file_sha256(historical) != CHAMBER:
        raise ValueError("Wrong historical chamber ranker")
    digests = json.loads(historical.read_bytes())["outputs"]
    previous = {k: OLD / "final/predictions" / k / "report.json" for k in chamber}
    if not all(file_sha256(p) == digests[str(p)] for p in previous.values()):
        raise ValueError("Changed historical clock")
    files = [
        Path(__file__),
        Path("scripts/entrance_inputs.py"),
        INBOX / "seal.json",
        *acoustics,
        LIVE / "seal.json",
        LIVE / "inputs/ungrouped.json",
        historical,
        *previous.values(),
        *(p for paths in live.values() for p in paths),
        *(v[2].parent / "original/ledger.json" for v in live.values()),
        *inputs(chamber),
        *Path("experiments/entrance").glob("*.py"),
        *Path("symphony/engraving").glob("*.py"),
        *Path("experiments/values").glob("*.py"),
        "symphony/chamber.py",
        "symphony/transcribe.py",
        "symphony/quantize.py",
        "symphony/placement.py",
        "experiments/chamber/length.py",
        "orchestra/parts.py",
        "orchestra/notation.py",
    ]
    jobs = [(k, v, "live", dest / "live") for k, v in live.items()]
    jobs.extend((k, (*v, previous[k]), "chamber", dest / "chamber") for k, v in chamber.items())
    run = begin_run(
        Path.cwd(),
        dest,
        inputs=files,
        outputs=[root / k / "report.json" for k, _, _, root in jobs],
        output_dirs=[dest / "live", dest / "chamber"],
        settings={
            "prior_panels_exposed": True,
            "live_budget": "ungrouped",
            "primary": "entrance",
            "timing": "elapsed_pitch_onset",
        },
    )
    print("Freeze", run.freeze_digest, flush=True)
    for folder in ("live", "chamber"):
        (dest / folder).mkdir()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(record, jobs))
    digest = run.seal()
    verify_run(Path.cwd(), dest, digest)
    print(
        "Exports",
        sum(r[0] for r in results),
        "failures",
        sum(r[1] for r in results),
        "seal",
        digest,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = p.parse_args()
    predict(args.out, args.workers)
