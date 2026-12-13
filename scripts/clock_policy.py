"""Compare a compound pickup prior and a conservative whole-bar correction policy."""

import argparse
import json
from itertools import product
from pathlib import Path

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.pulse_policy import choose

from .duet_data import dump


def clocks(run, seal, inputs, out):
    files = verify_run(Path.cwd(), run, seal)
    for name, p in inputs.items():
        dest = run / name
        if not {str(dest / "clock.json"), str(dest / "report.json")} <= files.keys():
            raise ValueError("Unsealed prior clock")
        frozen = json.loads((run / "freeze.json").read_bytes())
        if frozen["inputs"].get(str(p)) != file_sha256(p):
            raise ValueError("Prior timing differs from its declaration")
    outputs = [
        out / f"{name}-{int(a)}{int(b)}" / f
        for name in inputs
        for a, b in product([0, 1], repeat=2)
        for f in ("clock.json", "report.json")
    ]
    record = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *files,
            *inputs.values(),
            run / "freeze.json",
            run / "seal.json",
            "experiments/conductor/clock.py",
            "experiments/pulse_policy/__init__.py",
            Path(__file__),
            "scripts/duet_data.py",
        ],
        settings={"prior": seal, "development": True, "arms": ["restrict", "subdivision"]},
        outputs=outputs,
    )
    for name, p in inputs.items():
        prior = Clock.from_dict(json.loads(p.read_bytes())["clock"])
        revised = Clock.from_dict(json.loads((run / name / "clock.json").read_bytes()))
        report = json.loads((run / name / "report.json").read_bytes())
        for a, b in product([0, 1], repeat=2):
            clock, detail = choose(prior, revised, report, restrict=bool(a), subdivision=bool(b))
            folder = out / f"{name}-{a}{b}"
            dump(folder / "clock.json", clock.as_dict())
            detail.update(
                attacks_sha256=report["attacks_sha256"],
                clock_sha256=file_sha256(folder / "clock.json"),
            )
            dump(folder / "report.json", detail)
            print(folder.name, len(clock.meters), clock.pickup, len(detail["accepted"]))
    sig = record.seal()
    verify_run(Path.cwd(), out, sig)
    print("Policy seal", sig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--input", nargs=2, action="append", required=True, metavar=("KEY", "ANALYSIS"))
    args = p.parse_args()
    clocks(args.run, args.seal, {k: Path(v) for k, v in args.input}, args.out)
