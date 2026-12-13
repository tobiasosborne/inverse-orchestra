"""Rehearse the full locked movement pipeline on the laboratory's own miniature."""

import argparse
import hashlib
import shutil
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from symphony.engraving import audit_musicxml, write_musicxml
from symphony.score import Score

from . import classical_acquire, movement_isolate
from . import classical_gate as gate
from .classical_grade import compare, inspect_xml, prediction_identity
from .movement_read import LOCK, WAVE, plan

ORIGINAL = Path("outputs/section-play/ensemble-v2")
SEAL = "runs/classical/first-seal.json"
RAW = "runs/classical/private/source.json"
ACQUISITION = "runs/classical/private/acquisition.json"


def prepare(root, source, device, workers):
    root.mkdir(exist_ok=False, parents=True)
    (root / ".venv").symlink_to(Path(".venv").resolve(), target_is_directory=True)
    cfg = plan(device, workers)
    for name in cfg["inputs"]:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, dest)
    body = (source / "01_readback_orchestra.wav").read_bytes()
    marker = gate.record_write(
        root / RAW,
        {
            "recording": {
                "direct_url": "https://example.invalid/audio",
                "bytes": len(body),
                "imslp_sha1": hashlib.sha1(body, usedforsecurity=False).hexdigest(),
            }
        },
    )
    signature = gate.freeze(root, cfg, str(LOCK))
    with patch.object(classical_acquire, "urlopen", return_value=BytesIO(body)):
        acquired = classical_acquire.acquire(root, RAW, marker, str(LOCK), signature)
    key = acquired["audio_sha256"]
    movement_isolate.run(root, signature, key)
    return gate.seal(
        root,
        str(LOCK),
        signature,
        str(WAVE),
        key,
        SEAL,
        acquisition_path=ACQUISITION,
        acquisition_digest=acquired["acquisition_sha256"],
        source_digest=marker,
    )


def inspect(root, source, signature):
    sealed = gate.verify_seal(root, SEAL, signature)
    gold = Score.load(source / "audition_score.json")
    reference = write_musicxml(gold, root / "reference.musicxml")
    audit_musicxml(gold, reference)
    truth = inspect_xml(reference, {c.code: c.code for c in gold.chairs})
    reports = {}
    for name, submission in sealed["variants"].items():
        if submission["status"] != "success":
            raise ValueError(f"Synthetic pipeline failed for {name}")
        path = f"outputs/classical/{name}/concert.musicxml"
        variant, primary, roster = prediction_identity(
            root, sealed, path, submission["files"][path]
        )
        pred = inspect_xml(root / path, {key: chair.code for key, chair in roster.items()})
        identities = {c.code: c.part.name for c in (*gold.chairs, *roster.values())}
        reports[name] = compare(truth, pred, identities) | {"primary": variant == primary}
        print(name, reports[name]["part_identity"]["total"], flush=True)
    return gate.record_write(
        root / "synthetic-grade.json", {"prediction_seal": signature, "results": reports}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/movement-rehearsal"))
    p.add_argument("--source", type=Path, default=ORIGINAL)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = p.parse_args()
    base = args.out.resolve()
    digest = prepare(base, args.source, args.device, args.workers)
    print("Synthetic seal", digest, flush=True)
    print("Synthetic grade", inspect(base, args.source, digest))
