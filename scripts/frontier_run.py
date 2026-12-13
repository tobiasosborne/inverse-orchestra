"""One-off benchmark replay in an isolated reader. No reference or published MIDI mounts."""

import argparse
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.provenance import _write_record, begin_run, file_sha256, verify_run

from .anonymous_audio import execute
from .frontier_listen import DEST

ROOT = Path("runs/frontier")
FIRST = Path("outputs/frontier/first")
PH = ROOT / "sets/phenicx"
PH_KEYS = {
    "beethoven": "fb0af29a0076a0dea1c7d965c98e08fc5e821cd1ece163cba5e39ded3d7f735a",
    "bruckner": "ae3295961c55af3db2166eaafe2388841765965acc0164bfe5289557d9a54891",
    "mahler": "b0820c676b8afc967186c1d03678122fa917a9cc95eb377996880595377c0c67",
    "mozart": "e5e9e455a87dd07e1f143736f7aef67bbca7c3c608372cf0c69755599fce64e9",
}


def recordings():
    from .chamber_data import AUDIO, panels
    from .part_motion_predict import panel
    from .sections_audio import bsed

    b = {p.stem: w for p, w in zip(panel(), bsed()[48:], strict=True)}
    u = {
        r["files"][0]["sha256"]: AUDIO / (r["files"][0]["sha256"] + ".wav")
        for r in panels()["test"]
    }
    p = {k: PH / "wav" / (work + ".wav") for work, k in PH_KEYS.items()}
    if len(b | u | p) != 60 or not all(file_sha256(w) == k for k, w in (b | u | p).items()):
        raise ValueError("Unexpected audio or subset")
    return {"phenicx": p, "bsed": b, "urmp": u}


def run(folder, device):
    from .movement_runtime import runtime
    from .selfplay_forecast import worker_files

    if version("dettato") != "2.0.1":
        raise ValueError("Use the pinned Dettato package")
    waves = recordings()
    mounted = sorted(
        {"scripts/frontier_listen.py"}
        | {
            str(p)
            for p in worker_files()
            if p.name != "selfplay_worker.py"
            and ("selfplay" not in p.parts or p.name == "front.py")
        }
    )
    dependencies = [
        *mounted,
        Path(__file__),
        "scripts/anonymous_audio.py",
        "scripts/movement_runtime.py",
        "scripts/selfplay_forecast.py",
        "scripts/part_motion_predict.py",
        "scripts/chamber_data.py",
        "scripts/sections_audio.py",
        "benchmarks/frontier.md",
        "benchmarks/urmp.json",
    ]
    tracked = [str(p) for p in dependencies if Path(p).suffix in (".py", ".md", ".sha256")]
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", *tracked], check=True, stdout=subprocess.DEVNULL
    )
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *tracked], check=True)
    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    root = Path.cwd()
    installed = runtime(root, device)
    lock = begin_run(
        root,
        folder,
        inputs=[*dependencies, *(v for rows in waves.values() for v in rows.values())],
        output_dirs=[folder / name for name in waves],
        settings={
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "library": version("dettato"),
            "device": device,
            "installed": installed,
            "seed": 401,
            "waves": {name: sorted(v) for name, v in waves.items()},
            "mounted": mounted,
        },
    )
    print("Freeze", lock.freeze_digest, flush=True)
    for name, tracks in waves.items():
        dest = folder / name
        dest.mkdir()
        print(name, len(tracks), flush=True)
        arms = ("dettato", "joint") if name == "phenicx" else ("dettato",)
        with TemporaryDirectory(dir="runs") as temp:
            try:
                execute(
                    root,
                    mounted,
                    read={f"input/{k}.wav": w for k, w in tracks.items()},
                    write={DEST: dest, "work": Path(temp)},
                    module="scripts.frontier_listen",
                    args=(device, "paired" if name == "phenicx" else "baseline"),
                    cuda=device == "cuda",
                )
            except subprocess.CalledProcessError as e:
                print("Worker failure", name, e.returncode, flush=True)
        for k in tracks:
            receipt = dest / k / "attempt.json"
            if not receipt.exists():
                _write_record(receipt, {arm: {"failed": "interrupted"} for arm in arms})
    if installed != runtime(root, device):
        raise ValueError("Runtime changed under evaluation")
    seal = lock.seal()
    verify_run(root, folder, seal)
    print("Forecast seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FIRST)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    run(a.out, a.device)
