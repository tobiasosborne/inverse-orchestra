"""Run the entire gate on a short synthetic tone with no network or score source."""

import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import scripts.classical_acquire as acquisition
from experiments.conductor import Clock
from orchestra.parts import REF_NAMES
from scripts.classical_gate import freeze, seal, verify_seal
from scripts.classical_issue import issue
from symphony.quantize import arrange
from symphony.score import Attack, Chair


def main():
    parent = Path("runs/classical/work")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="synthetic-", dir=parent) as tmp:
        root = Path(tmp).resolve()
        for folder in ("src", "runs/classical/private", "outputs/classical"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        (root / "src/model.py").write_text("# unrelated synthetic fixture\n")
        plan = {
            "inputs": ["src/model.py"],
            "variants": {
                "primary": "outputs/classical/primary",
                "control": "outputs/classical/control",
            },
            "settings": {
                "information_budget": "audio-only",
                "device": "cpu",
                "workers": 1,
                "primary_variant": "primary",
                "revision": "synthetic-fixture",
            },
        }
        frozen = freeze(root, plan, "runs/classical/freeze.json")
        synthetic = root / "tone.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.1",
                "-metadata",
                "title=synthetic-fixture-only",
                "-c:a",
                "pcm_s16le",
                str(synthetic),
            ],
            check=True,
        )
        body = synthetic.read_bytes()
        source = root / "runs/classical/private/source.json"
        source.write_text(
            json.dumps(
                {
                    "recording": {
                        "direct_url": "https://example.invalid/synthetic",
                        "bytes": len(body),
                        "imslp_sha1": hashlib.sha1(body, usedforsecurity=False).hexdigest(),
                    }
                }
            )
        )
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        previous = acquisition.urlopen
        acquisition.urlopen = lambda *_args, **_kwargs: io.BytesIO(body)
        try:
            acquired = acquisition.acquire(
                root,
                "runs/classical/private/source.json",
                source_sha,
                "runs/classical/freeze.json",
                frozen,
            )
        finally:
            acquisition.urlopen = previous
        audio_sha = acquired["audio_sha256"]
        audio = root / "runs/classical/input/audio.wav"
        if b"synthetic-fixture-only" in audio.read_bytes():
            raise ValueError("Synthetic input metadata was not stripped")
        clock = Clock(
            times=np.array([0.0, 1.0, 2.0]),
            quarters=np.array([0.0, 1.0, 2.0]),
            bars=np.array([0.0, 2.0]),
            meters=((2, 4),),
        )
        attacks = (Attack(0.1, 0.6, 60, Chair(REF_NAMES["Violin"]), 80, 0.9, 0.9),)
        yes = issue(
            root,
            "runs/classical/freeze.json",
            frozen,
            "runs/classical/input/audio.wav",
            audio_sha,
            "primary",
            lambda: arrange(attacks, clock),
        )

        def fail():
            raise ValueError("synthetic control failure")

        no = issue(
            root,
            "runs/classical/freeze.json",
            frozen,
            "runs/classical/input/audio.wav",
            audio_sha,
            "control",
            fail,
        )
        sealed = seal(
            root,
            "runs/classical/freeze.json",
            frozen,
            "runs/classical/input/audio.wav",
            audio_sha,
            "runs/classical/seal.json",
            acquisition_path="runs/classical/private/acquisition.json",
            acquisition_digest=acquired["acquisition_sha256"],
            source_digest=source_sha,
        )
        checked = verify_seal(root, "runs/classical/seal.json", sealed)
        assert yes["status"] == "success" and no["status"] == "failure"
        assert checked["variants"]["primary"]["status"] == "success"
        assert checked["variants"]["control"]["status"] == "failure"
    print(
        "Synthetic-only acquisition, anonymous PCM export, edition, failure record and seal verified; no network used."
    )


if __name__ == "__main__":
    main()
