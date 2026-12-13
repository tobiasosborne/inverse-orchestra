"""Three releases. Keep original song identifiers outside the forecast process."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiments.provenance import begin_run, file_sha256, verify_run
from scripts.lied_data import INDEX, TEST, URL, acquire, associate, index, write_index
from scripts.lied_grade import ANSWERS, AUDIO, FIRST, audit
from scripts.lied_infer import DEFAULT, FITS, LOCK


def verify_commit(revision):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"], text=True
    ).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], check=True)
    for path in [
        *Path("experiments/lied").glob("*.py"),
        *Path("experiments/singing").glob("*.py"),
        *[
            Path("scripts") / f"lied_{script}.py"
            for script in ("data", "fit", "bundle", "infer", "release", "grade", "development")
        ],
        Path("benchmarks/lied.md"),
        Path("benchmarks/lied-decision.md"),
    ]:
        blob = subprocess.check_output(["git", "show", f"{commit}:{path}"])
        if blob != path.read_bytes():
            raise ValueError(f"Changed protocol or code at {path}")
    return commit


def release(args):
    if args.answers.exists():
        raise FileExistsError("Reference release already present")
    if args.stage == "audio":
        revision = verify_commit(args.digest)
        lock = json.loads(args.lock.read_text())
        if args.lock == LOCK and args.lock.read_bytes() != subprocess.check_output(
            ["git", "show", f"{revision}:{LOCK}"]
        ):
            raise ValueError("Model decision not committed")
        index()
        verify_run(Path.cwd(), args.bank, lock["bank_seal"])
        if file_sha256(args.bank / "model.json") != lock["model"]:
            raise ValueError("Incompatible model")
        for name, seal in lock["seals"].items():
            verify_run(Path.cwd(), args.fits / name, seal)
        run = begin_run(
            Path.cwd(),
            args.audio,
            inputs=[
                Path(__file__),
                INDEX,
                args.lock,
                "benchmarks/lied.md",
                "benchmarks/lied-decision.md",
            ],
            output_dirs=[args.audio / "wav"],
            settings={"commit": revision, "url": URL, "model": lock["model"]},
        )
        acquire(args.audio, TEST, True)
        seal = run.seal()
        verify_run(Path.cwd(), args.audio, seal)
        print("Audio", seal)
    elif args.stage == "forecast":
        files = verify_run(Path.cwd(), args.audio, args.digest)
        spec = json.loads((args.audio / "freeze.json").read_text())["settings"]
        verify_commit(spec["commit"])
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.lied_infer",
                *sorted(files),
                "--out",
                str(args.prediction),
                "--device",
                args.device,
                "--controls",
                "--digest",
                spec["model"],
                "--bank",
                str(args.bank),
                "--fits",
                str(args.fits),
                "--lock",
                str(args.lock),
            ],
            check=True,
        )
        seal = file_sha256(args.prediction / "seal.json")
        _, support = audit(args.prediction, seal, args.audio)
        print("Verified", len(support), "anonymous recordings", seal)
    else:
        audit(args.prediction, args.digest, args.audio)
        run = begin_run(
            Path.cwd(),
            args.answers,
            inputs=[
                Path(__file__),
                INDEX,
                "scripts/lied_grade.py",
                "experiments/lied/measure.py",
                "scripts/lied_data.py",
                args.prediction / "seal.json",
            ],
            outputs=[args.answers / "pairs.json"],
            output_dirs=[args.answers / "csv"],
            settings={"prediction": args.digest},
        )
        waves = associate(args.audio / "wav", TEST)
        notes = acquire(args.answers, TEST, False)
        write_index(args.answers, waves, notes)
        seal = run.seal()
        verify_run(Path.cwd(), args.answers, seal)
        print("Annotations", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audio", "forecast", "annotations"))
    parser.add_argument(
        "digest",
        help="Code commit for audio, audio seal for forecast, forecast seal for annotations",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--bank", type=Path, default=DEFAULT)
    parser.add_argument("--fits", type=Path, default=FITS)
    parser.add_argument("--audio", type=Path, default=AUDIO)
    parser.add_argument("--answers", type=Path, default=ANSWERS)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--prediction", type=Path, default=FIRST)
    release(parser.parse_args())
