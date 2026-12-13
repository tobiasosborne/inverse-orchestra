"""Print and replay the two automatic drafts from the same neutral performance."""

import argparse
from pathlib import Path

from experiments.provenance import _write_record, file_sha256, verify_run
from symphony.engraving import audit_publication, publish
from symphony.study import MovementInput, build_desk

from .cycle_grade import recovered
from .cycle_run import BASE, FIRST, WAVES
from .symphony_perform import perform


def run(folder, seal, out, workers):
    predictions = verify_run(Path.cwd(), folder, seal)
    if out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Keep the edition outside the sealed predictions")
    key = WAVES["neutral"]
    original = BASE / "neutral/ensemble.wav"
    if file_sha256(original) != key:
        raise ValueError("The scheduled input recording changed")
    out.mkdir(parents=True, exist_ok=False)
    cards = []
    receipts = {}
    for name, title in (
        ("single", "Orchestral reader"),
        ("pooled", "Reader trained on synthetic pieces"),
    ):
        path = folder / key / name
        score = recovered(path, predictions)
        if score is None:
            receipts[name] = {"ok": False}
            continue
        printed = out / name / "edition"
        sound = out / name / "readback"
        ledger = path / "ledger.json"
        publish(
            score,
            printed,
            title="The Tern",
            subtitle=title + " · Automatic study",
            composer="Inverse Orchestra",
            workers=workers,
            part_musicxml=True,
            condense=False,
            rehearsal_interval=4,
        )
        audit = printed / "audit.json"
        digest = file_sha256(audit)
        check = audit_publication(score, printed, expected_audit_sha256=digest)
        if check["score_sha256"] != predictions[str(ledger)]:
            raise ValueError("Published score differs from the original prediction")
        playback = perform(ledger, sound, workers=workers, preset="chamber_orchestra")
        cards.append(
            MovementInput(
                name,
                ledger,
                printed / "conductor.pdf",
                sound / "mix.wav",
                title=title,
                edition_audit=audit,
                edition_audit_sha256=digest,
                readback_receipt=sound,
                original=original,
                hearing=original,
                hearing_origin=0.0,
            )
        )
        receipts[name] = {
            "ok": True,
            "ledger": check["score_sha256"],
            "audit": digest,
            "playback": playback,
        }
    if cards:
        build_desk(
            cards, out / "desk", title="The Tern · Two automatic scores", workers=min(4, workers)
        )
    verify_run(Path.cwd(), folder, seal)
    print(
        "Release SHA-256",
        _write_record(
            out / "release.json", {"forecast": seal, "neutral": key, "editions": receipts}
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, default=Path("outputs/tern/study"))
    p.add_argument("--forecast", type=Path, default=FIRST)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    a = p.parse_args()
    run(a.forecast, a.seal, a.out, a.workers)
