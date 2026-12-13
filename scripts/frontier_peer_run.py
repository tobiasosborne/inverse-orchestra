"""Run the public noPS demo on exactly the anonymous comparison waveforms."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.provenance import _write_record, begin_run, file_sha256, verify_run

from .anonymous_audio import execute
from .frontier_peer import CHECKPOINT, EXPECTED, TAG
from .frontier_run import ROOT, recordings
from .movement_runtime import installed, runtime

SOURCE = ROOT / "yourmt3"
FILES = [
    "scripts/frontier_peer.py",
    "scripts/frontier_listen.py",
    "experiments/__init__.py",
    "experiments/provenance/__init__.py",
]
DEFAULT = Path("outputs/frontier/yourmt3")


def run(folder, device):
    waves = recordings()
    if file_sha256(SOURCE / CHECKPOINT) != EXPECTED:
        raise ValueError("Unexpected checkpoint")
    for filename, digest in [
        ("model_helper.py", "47706291e10a0d25aef768ef276de3bfcdf98175141d57802b571917c6de4d3a"),
        ("app.py", "16d46c61399723079ce9606d28b50720336c51475e6a36cbaca861a41fd274e2"),
    ]:
        if file_sha256(SOURCE / filename) != digest:
            raise ValueError("Different demo")
    envs = {f"vendor/{n}": ROOT / n for n in ("ymt-env", "scorer-env")}
    software = [p / n for p in envs.values() for n in installed(p)]
    files = [
        *FILES,
        Path(__file__),
        "scripts/anonymous_audio.py",
        "scripts/movement_runtime.py",
        "scripts/frontier_run.py",
        "scripts/sections_audio.py",
        "scripts/chamber_data.py",
        "scripts/part_motion_predict.py",
        "benchmarks/frontier-peer.md",
        "benchmarks/frontier.md",
        "benchmarks/urmp.json",
    ]
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *files], check=True)
    lib = [
        SOURCE / "model_helper.py",
        SOURCE / "app.py",
        SOURCE / CHECKPOINT,
        *sorted((SOURCE / "amt/src").rglob("*.py")),
    ]
    frozen = begin_run(
        Path.cwd(),
        folder,
        inputs=[*files, *lib, *software, *(w for rows in waves.values() for w in rows.values())],
        output_dirs=[folder / n for n in waves],
        settings={
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "upstream": TAG,
            "device": device,
            "installed": runtime(Path.cwd(), device),
            "model": EXPECTED,
            "seed": 401,
            "waves": {n: sorted(v) for n, v in waves.items()},
        },
    )
    print("Freeze", frozen.freeze_digest, flush=True)
    read = envs | {"vendor/yourmt3/" + str(p.relative_to(SOURCE)): p for p in lib}
    read.update({f"input/{k}.wav": p for rows in waves.values() for k, p in rows.items()})
    with TemporaryDirectory(dir="runs") as temp:
        dest = Path(temp) / "predictions"
        midi = Path(temp) / "midi"
        dest.mkdir()
        midi.mkdir()
        try:
            execute(
                Path.cwd(),
                FILES,
                read=read,
                write={"forecast": dest, "model_output": midi},
                module="scripts.frontier_peer",
                args=(device,),
                cuda=device == "cuda",
            )
        except subprocess.CalledProcessError as e:
            print("Worker failure", e.returncode, flush=True)
        for name, tracks in waves.items():
            (folder / name).mkdir()
            for k in tracks:
                result = folder / name / k
                if (dest / k).exists():
                    (dest / k).rename(result)
                if (midi / (k + ".mid")).is_file():
                    result.mkdir(exist_ok=True)
                    (midi / (k + ".mid")).rename(result / "demo.mid")
                if not (result / "attempt.json").exists():
                    _write_record(result / "attempt.json", {"yourmt3": {"failed": "interrupted"}})
    seal = frozen.seal()
    verify_run(Path.cwd(), folder, seal)
    print("Forecast seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    run(a.out, a.device)
