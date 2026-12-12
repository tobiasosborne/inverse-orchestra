"""Reproduce the local CPU fits in dependency order. Each stage refuses to overwrite a run."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Include tree controls, stereo-only and nested cross-validation",
    )
    args = parser.parse_args()
    root = Path("runs/polyphony")
    root.mkdir(exist_ok=True, parents=True)
    records = {}

    def train(name, *params):
        command = [sys.executable, "-m", "scripts.polyphony_" + name, *params]
        start = time.perf_counter()
        keys = {}
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                fields = line.split()
                if len(fields) == 2 and fields[0] in ("seal", "receipt"):
                    keys[fields[0]] = fields[1]
            if proc.wait() != 0:
                raise subprocess.CalledProcessError(proc.returncode, command)
        records[name] = {**keys, "seconds": time.perf_counter() - start}
        return keys["seal"]

    prior = train("priors")
    observations = train("prepare", prior)
    graph = train("graph", observations)
    timing = train("timing", observations)
    train("pack", prior, graph, timing)
    if args.diagnostics:
        train("trees", observations)
        train("stereo", observations)
        train("nested", observations)
    with (root / "stages.json").open("x") as f:
        json.dump(records, f, sort_keys=True, indent=2)
    print("Retain these local digests independently", flush=True)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
