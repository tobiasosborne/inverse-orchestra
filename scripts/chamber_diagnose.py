"""Post-release diagnostics of clock errors on the unchanged chamber MusicXML files."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.provenance import file_sha256
from experiments.provenance.history import verify_history
from symphony.score import Chair, Score

from .beethoven_grade import read_musicxml, tally
from .chamber_data import GRADING
from .chamber_grade import RESULT, check_panel
from .chamber_metrics import grade_attacks, summarize_panel
from .chamber_reference import _sequence_agreement, load_reference, locate_midi
from .duet_data import dump
from .duet_metrics import pair

GRADE = Path("outputs/chamber/verified-grade")
REPORT = "2053b282927c8dc68847420419a9efb56087cbc57281d45a33fdac745e815a0b"
RATES = tuple(map(Fraction, ("1/4", "1/3", "1/2", "2/3", "3/4", "1", "4/3", "3/2", "2", "3", "4")))


def link(score, ref):
    """Use only performers with a forced ordered match from the annotation to MIDI."""
    targets = []
    for c in ref.chairs:
        performance = [a for a in ref.attacks if a.chair == c]
        midi = [m for m in ref.midi.notes if m.chair == c]
        _, fixed = _sequence_agreement(
            np.array([m.pitch for m in midi]), np.array([a.pitch for a in performance])
        )
        for i, j in fixed:
            a = performance[j]
            targets.append((a.start, a.end, a.pitch, midi[i].start))
    targets.sort()
    heard = np.array([row[:3] for row in targets], float).reshape(-1, 3)
    written = np.array([(a.start, a.end, a.pitch) for _, a in score.rows()], float).reshape(-1, 3)
    ref_id, pred_id = pair(heard, written, player=False).T
    return sorted(
        (Fraction(score.notes[i].start, 24), targets[j][3])
        for i, j in zip(pred_id, ref_id, strict=True)
    )


def fit_grid(pairs):
    """One diagnostic rate and phase per recording. No local warping."""
    n = len(pairs) // 2
    slopes = [
        float((b2 - b1) / (a2 - a1))
        for (a1, b1), (a2, b2) in zip(pairs, pairs[n:])
        if a2 > a1 and b2 > b1
    ]
    if not slopes:
        return Fraction(1), Fraction(0)
    ratio = np.median(slopes)
    rate = min(RATES, key=lambda r: abs(np.log(ratio / float(r))))
    phase = Counter(b - rate * a for a, b in pairs).most_common(1)[0][0]
    return rate, phase


def views(pitch, section, bar, meter, pos, start, duration, rate, phase):
    nominal = Fraction(4 * meter[0], meter[1])
    for name, key, length in (
        ("strict", (bar, meter, pos), duration),
        ("same_bar", (bar, pos), duration),
        ("relative_bar", (bar, pos / nominal), duration / nominal),
        ("elapsed", (start,), duration),
        ("scaled", (rate * start,), rate * duration),
        ("shifted", (rate * start + phase,), rate * duration),
    ):
        yield name + "_onset", (pitch, section, *key)
        yield name + "_span", (pitch, section, *key, length)


def counts(notes):
    result = {}
    for args in notes:
        for name, key in views(*args):
            result.setdefault(name, Counter())[key] += 1
    return result


def compare(ledger, pred, ref):
    pairs = link(ledger, ref)
    rate, phase = fit_grid(pairs)
    if not ref.midi.notes or any(m.release_ambiguous or not m.duration for m in ref.midi.notes):
        raise ValueError("This diagnostic requires the original fully supported panel")
    truth = counts(
        (m.pitch, m.chair.section, *locate_midi(ref.midi, m.start), m.start, m.duration, 1, 0)
        for m in ref.midi.notes
    )
    produced = counts(
        (n.pitch, n.section, n.bar, n.meter, n.position, n.elapsed, n.duration, rate, phase)
        for n in pred.notes
    )
    info = {
        "fits": len(pairs),
        "correct_rate_only": sum(rate * a == b for a, b in pairs),
        "correct_rate_phase": sum(rate * a + phase == b for a, b in pairs),
        "rate": str(rate),
        "phase": str(phase),
        "bars": [len(pred.measures), len(ref.midi.measures)],
        "initial_meter": [pred.measures[0].meter, ref.midi.measures[0].meter],
    }
    for k, target in truth.items():
        guess = produced.get(k, Counter())
        info[k] = tally((guess & target).total(), guess.total(), target.total())
    return info


def run(output):
    if output.exists():
        raise FileExistsError(output)
    seal = json.loads(Path("benchmarks/chamber-seal.json").read_text())["seal"]
    rows = check_panel(RESULT, seal, False)
    verify_history(Path.cwd(), GRADE, REPORT)
    signed = json.loads((GRADE / "recordings.json").read_text())
    arms = ("audio", "unisons", "adapted", "shared")
    table = {k: {} for k in arms}
    coverage = Counter()
    for row in rows:
        key = row["id"]
        ref = load_reference(row, GRADING)
        for k in ("export_grid_unambiguous_spans", "notes", "corroborated_bars"):
            coverage[k] += ref.midi.diagnostics[k]
        source = RESULT / "predictions" / row["files"][0]["sha256"]
        for arm in arms:
            s = Score.load(source / arm / "ledger.json")
            x = read_musicxml(
                source / arm / "concert.musicxml",
                {c.code: (c.section, c.desk) for c in s.chairs},
                concert_pitch=True,
            )
            result = compare(s, x, ref)
            for suffix in ("onset", "span"):
                if (
                    result["strict_" + suffix]
                    != signed[key]["scores"][arm]["nominal_absolute_section_" + suffix]
                ):
                    raise ValueError("Original grade changed")
            literal = ref
            if key == "15":
                literal = replace(
                    ref,
                    attacks=tuple(
                        replace(a, chair=Chair(5, 3)) if a.chair.section == 6 else a
                        for a in ref.attacks
                    ),
                )
            result["literal_suffix"] = grade_attacks(s.attacks, literal)["section100"]
            table[arm][key] = result
    metrics = {arm: summarize_panel(data, rows) for arm, data in table.items()}
    for arm, m in metrics.items():
        print(arm, {k: round(v["mean_f1"] * 100, 2) for k, v in m["work_balanced"].items()})
    verify_history(Path.cwd(), GRADE, REPORT)
    check_panel(RESULT, seal, False)
    dump(
        output,
        {
            "prediction": seal,
            "grade": REPORT,
            "coverage": coverage,
            "by_recording": table,
            "summary": metrics,
        },
    )
    print(file_sha256(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/chamber/post-release.json"))
    run(p.parse_args().out)
