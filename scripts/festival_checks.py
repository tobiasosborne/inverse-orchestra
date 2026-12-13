"""Post-hoc audit of the actual Amsterdam book and its role-assignment controls."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.views import VIEWS
from orchestra.parts import PERC
from symphony.chorus import CHOIR
from symphony.engraving import audit_midi, audit_musicxml, score_hash
from symphony.expression import ExpressionPlan
from symphony.score import PPQ, Score

from .choir_read_grade import split_proxy
from .concert_transfer import store
from .festival_book import PANEL, ROOT, inputs
from .festival_grade import DIGESTS, assess, source
from .festival_voices import separate
from .gatescore_predict import checked, signed
from .mahler_check import FPS, roll, spectrum, warp
from .mahler_reference_proxy import midi_roll
from .singing_proxy import compare, sample, vocal_roll

BOOK = Path("benchmarks/festival-edition.json")
MIDIS = {
    **DIGESTS,
    2: "6657af3fca1c9d129566d4f149ee99db8f1dad25790d33a30085618dc962c612",
    4: "c052b61bb24f76fd87664b1a00d6869d2eb975075948f631c7acf37dbaf68d42",
}
WAVS = {
    2: Path("runs/concert/andante/performance.wav"),
    4: Path("runs/aria/concert/performance.wav"),
}


def pitch_offset(reference, steps):
    """No register wrap. Silence extends beyond the test range."""
    if type(steps) is not int or not 0 < abs(steps) < 128:
        raise ValueError("Invalid pitch offset")
    moved = np.roll(reference, steps, axis=-1)
    if steps < 0:
        moved[..., steps:] = False
    else:
        moved[..., :steps] = False
    return moved


def simple_roles(pitches, *, nearest):
    """Independent uncrossed assignments, without any temporal model or singer evidence."""
    sorted_pitches = np.zeros((4, len(pitches), 128), dtype=bool)
    center = np.array([70, 63, 56, 48])
    for t, frame in enumerate(pitches):
        p = np.flatnonzero(frame)[::-1]
        if len(p) > 4:
            raise ValueError("The fixed role comparison needs at most four distinct pitches")
        roles = range(len(p))
        if nearest:
            roles = min(
                combinations(range(4), len(p)),
                key=lambda g: float(np.sum((center[list(g)] - p) ** 2)),
            )
        for k, midi in zip(roles, p, strict=True):
            sorted_pitches[k, t, midi] = True
    return sorted_pitches


def joint(lines, truth):
    result = compare(lines.reshape(-1, 128), truth.reshape(-1, 128))
    return {
        k: result[k]
        for k in ("matches", "estimated", "expected", "precision", "recall", "pitch_set_f1")
    }


def roles(heard, written, truth, linear):
    if heard.shape != written.shape or truth.shape != heard.shape or truth.shape != linear.shape:
        raise ValueError("Incompatible vocal comparison")
    observed = heard.any(0)
    primary = separate(heard, truth)
    permutations_test = [
        joint(heard[list(perm)], truth)["pitch_set_f1"] for perm in permutations(range(4))
    ]
    counts = (truth.sum(axis=2) - 1).clip(min=0)
    return {
        "measured": joint(heard, truth),
        "measured_pitches": primary["set"],
        "written": joint(written, truth),
        "written_pitches": compare(written.any(0), truth.any(0)),
        "linear": joint(heard, linear),
        "shifted": joint(heard, np.roll(truth, 30 * FPS, axis=1)),
        "high_to_low": joint(simple_roles(observed, nearest=False), truth),
        "nearest_register": joint(simple_roles(observed, nearest=True), truth),
        "permuted_mean": float(np.mean(permutations_test)),
        "permutations_at_least_as_high": sum(x >= permutations_test[0] for x in permutations_test),
        "missing_from_role_capacity": counts.sum(axis=1).tolist(),
        "missing_from_four_pitch_cap": primary["missing_from_four_pitch_cap"],
        "lost_to_unison_pooling": primary["lost_to_unison_pooling"],
        "sounding_frames": primary["voiced"],
        "exact_voiced_frames": primary["exact_voiced"],
        "spurious_frames": primary["silent_frames_with_calls"],
    }


def played(score, frames, chair=None):
    rows = [
        (float(score.time(n.start)), float(score.time(n.stop)), a.pitch)
        for n, a in score.rows()
        if a.part != PERC and (chair is None or a.chair == chair)
    ]
    return roll(rows, frames)


def grade(job):
    n, wav, midi, base, folder, records = job
    material = Score.load(folder / "ledger.json")
    edition = ROOT / "edition" / str(n)
    audit_musicxml(
        material,
        edition / "concert.musicxml",
        expression=ExpressionPlan.load(edition / "expression.json"),
    )
    audit_midi(material, edition / "score.mid")
    target = midi_roll(midi)
    index = warp(spectrum(wav), target)
    straight = np.linspace(0, len(target) - 1, len(index)).round().astype(int)
    aligned = target[index]
    rolls = {
        "aligned": aligned,
        "shifted": np.roll(aligned, 30 * FPS, axis=0),
        "linear": target[straight],
    }
    data = assess(folder, source(midi), rolls)
    m = data["elapsed"]
    data["inventory_ceiling"] = (
        2 * min(m["reference"], m["predicted"]) / (m["reference"] + m["predicted"])
    )
    data["quarters_per_bar"] = float(material.bars[-1].stop / (PPQ * len(material.bars)))
    predicted = played(material, len(index))
    data["transposed"] = {
        str(v): compare(predicted, pitch_offset(aligned, v))["pitch_set_f1"]
        for v in (-12, -6, -1, 1, 6, 12)
    }
    if n == 5:
        responses = base / "chorus/evidence.npz"
        with np.load(responses, allow_pickle=False) as archive:
            heard = np.stack([sample(s, len(index)) for s in archive["lines"]])
        written = np.stack([played(material, len(index), chair) for chair in CHOIR])
        parts = split_proxy(midi, None)
        if not np.array_equal(parts.any(0), vocal_roll(midi)):
            raise ValueError("Vocal reference tracks disagree")
        data["voices"] = roles(heard, written, parts[:, index], parts[:, straight])
        previously = json.loads((ROOT / "recovery-voices/parts/report.json").read_bytes())
        checks = data["voices"]["measured"]
        if (
            any(previously["joint"][k] != v for k, v in checks.items())
            or data["voices"]["measured_pitches"] != previously["set"]
        ):
            raise ValueError("Role counts differ from the separately frozen grade")
        meta = json.loads((base / "chorus/attempt.json").read_bytes())
        available = {}
        for view in VIEWS:
            p = records[meta["views"][view.name]]
            with np.load(p, allow_pickle=False) as cache:
                available[view.name] = len(cache["meta"])
        data["view_rows"] = available
    return str(n), data


def prepare():
    files = [
        PANEL,
        BOOK,
        Path(__file__),
        "scripts/duet_data.py",
        "scripts/choir_read_grade.py",
        "scripts/festival_voices.py",
        "scripts/festival_grade.py",
        "scripts/festival_book.py",
        "scripts/concert_transfer.py",
        "scripts/singing_proxy.py",
        "scripts/mahler_check.py",
        "scripts/mahler_reference_proxy.py",
        "scripts/gatescore_predict.py",
        "symphony/chorus.py",
        "symphony/score.py",
        "orchestra/parts.py",
        "experiments/sections/views.py",
        *Path("symphony/engraving").glob("*.py"),
    ]
    earlier = ROOT / "recovery-voices/parts"
    pin = json.loads(PANEL.read_bytes())["5"]["recovery_voice_grade"]
    files.extend(
        [
            checked(signed(earlier, pin), earlier / "report.json"),
            earlier / "seal.json",
            earlier / "freeze.json",
        ]
    )
    declared = json.loads(BOOK.read_bytes())
    if file_sha256(ROOT / "edition/mahler-ii.pdf") != declared["book"]:
        raise ValueError("Changed book")
    tasks = []
    for n, item in enumerate(declared["items"], 1):
        if item["movement"] != n:
            raise ValueError("Wrong movement order")
        directory = ROOT / "selection" / str(n)
        selected = signed(directory, item["selection"])
        full = directory / "full"
        required = [
            checked(selected, full / p) for p in ("ledger.json", "concert.musicxml", "score.mid")
        ]
        ledger = Score.load(required[0])
        printed = ROOT / "edition" / str(n)
        if (
            file_sha256(printed / "audit.json") != item["edition"]
            or score_hash(ledger) != item["ledger"]
        ):
            raise ValueError("Different publication")
        receipt = json.loads((printed / "audit.json").read_bytes())
        if (
            receipt["score_sha256"] != item["ledger"]
            or file_sha256(printed / "conductor.pdf") != receipt["files_sha256"]["conductor.pdf"]
        ):
            raise ValueError("Unexpected printed score")
        for filename in ("concert.musicxml", "score.mid", "expression.json"):
            actual = printed / filename
            if file_sha256(actual) != receipt["files_sha256"][filename]:
                raise ValueError("Publication changed")
            files.append(actual)
        seal, base, _, extra = inputs(n)
        acquired = signed(base, seal)
        source_wave = WAVS.get(n, Path("runs/festival/first") / str(n) / "performance.wav")
        code = json.loads((base / "freeze.json").read_bytes())["settings"]["audio"]
        reference = Path("data/grading") / f"{n}.mid"
        if file_sha256(source_wave) != code or file_sha256(reference) != MIDIS[n]:
            raise ValueError("Changed comparison pair")
        views = (
            {v: p for p, v in acquired.items() if p.parent == base / "evidence"} if n == 5 else {}
        )
        for file in views.values():
            checked(acquired, file)
        files.extend(
            [
                *required,
                source_wave,
                reference,
                base / "seal.json",
                base / "freeze.json",
                *extra,
                *views.values(),
                printed / "audit.json",
                printed / "conductor.pdf",
                directory / "seal.json",
                directory / "freeze.json",
            ]
        )
        tasks.append((n, source_wave, reference, base, full, views))
    if len(tasks) != 5:
        raise ValueError("Incomplete movement inventory")
    return files, tasks


def run(out, workers):
    files, jobs = prepare()
    report = out / "grades.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[*files, ROOT / "edition/mahler-ii.pdf"],
        outputs=[report],
        settings={
            "stage": "post-hoc comparison of the delivered edition",
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        results = dict(pool.map(grade, jobs))
    store(report, results)
    pin = frozen.seal()
    verify_run(Path.cwd(), out, pin)
    for k, data in results.items():
        print(k, data["elapsed"], data["frames"]["aligned"])
    print("Combined grade", pin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    a = p.parse_args()
    run(a.out, a.workers)
