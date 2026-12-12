"""Independent exact and elapsed-time metrics for the URMP grader."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

import numpy as np

from symphony.score import Attack, Score

from .beethoven_grade import WrittenScore, _tree, read_musicxml, tally
from .chamber_reference import ChamberReference, locate_midi

ATTACK_TOLERANCES = (50, 100)
NOTATION_SCOPES = ("elapsed", "nominal_absolute", "corroborated_absolute")


def _events(prediction):
    if prediction is None:
        return ()
    if isinstance(prediction, Score):
        return prediction.attacks
    return tuple(prediction)


def _time_matches(prediction, reference, tolerance, identity):
    predicted, actual = defaultdict(list), defaultdict(list)
    for note in prediction:
        predicted[identity(note)].append(note.start)
    for note in reference:
        actual[identity(note)].append(note.start)
    allowed = tolerance + 1e-8
    correct = 0
    for key in predicted.keys() & actual.keys():
        p, r = sorted(predicted[key]), sorted(actual[key])
        i = j = 0
        while i < len(p) and j < len(r):
            if p[i] < r[j] - allowed:
                i += 1
            elif p[i] > r[j] + allowed:
                j += 1
            else:
                correct += 1
                i += 1
                j += 1
    return tally(correct, len(prediction), len(reference))


def _pitch(note):
    return note.pitch


def _section_pitch(note):
    return note.chair.section, note.pitch


def _desk_pitch(note):
    return note.chair, note.pitch


def _breakdown(prediction, reference, declared, group, name):
    est, truth = defaultdict(list), defaultdict(list)
    for n in prediction:
        est[group(n)].append(n)
    for n in reference:
        truth[group(n)].append(n)
    return {
        name(key): {
            f"pitch{ms}": _time_matches(est[key], truth[key], ms / 1000, _pitch)
            for ms in ATTACK_TOLERANCES
        }
        for key in sorted(set(declared) | est.keys() | truth.keys())
    }


def grade_attacks(prediction: Score | Iterable[Attack] | None, reference: ChamberReference):
    """Score all acoustic attacks with one-to-one matches in audio-file seconds."""
    predicted, actual = _events(prediction), reference.attacks
    result = {
        f"{key}{ms}": _time_matches(predicted, actual, ms / 1000, identity)
        for key, identity in (("pitch", _pitch), ("section", _section_pitch), ("desk", _desk_pitch))
        for ms in ATTACK_TOLERANCES
    }
    result["by_section"] = _breakdown(
        predicted, actual, (c.section for c in reference.chairs), lambda n: n.chair.section, str
    )
    result["by_desk"] = _breakdown(
        predicted, actual, reference.chairs, lambda n: n.chair, lambda c: c.code
    )
    return result


def _exact_counts(prediction, ref):
    predicted, actual = Counter(prediction), Counter(ref)
    return tally((predicted & actual).total(), predicted.total(), actual.total())


def _predicted_key(n, scope, desk, span):
    key = (n.pitch, n.section)
    if desk:
        key += (n.desk,)
    if scope == "elapsed":
        key += (n.elapsed,)
    else:
        key += (n.bar, n.meter, n.position)
    return (*key, n.duration) if span else key


def _reference_key(n, location, scope, desk, span):
    key = (n.pitch, n.chair.section)
    if desk:
        key += (n.chair.desk,)
    key += (n.start,) if scope == "elapsed" else location
    return (*key, n.duration) if span else key


def _written_reference_rows(reference):
    midi = reference.midi
    scopes = {k: [] for k in NOTATION_SCOPES}
    for n in midi.notes:
        location = locate_midi(midi, n.start)
        scopes["elapsed"].append((n, location))
        if location is not None:
            scopes["nominal_absolute"].append((n, location))
            if location[0] in midi.corroborated_bars:
                scopes["corroborated_absolute"].append((n, location))
    return scopes


def _written_predictions(prediction, reference, scope):
    notes = prediction.notes if prediction is not None else ()
    midi = reference.midi
    if not midi.diagnostics.get("score_midi_layout_supported", True):
        return ()
    if scope == "elapsed":
        return notes
    if scope == "nominal_absolute":
        return notes if midi.measures else ()
    if midi.corroborated_bars and len(midi.corroborated_bars) == len(midi.measures):
        return notes
    return tuple(n for n in notes if n.bar in midi.corroborated_bars)


def grade_written(prediction: WrittenScore | None, reference: ChamberReference):
    """Grade an exported written score against exact MIDI coordinates."""
    scopes = _written_reference_rows(reference)
    result = {}
    for scope, rows in scopes.items():
        predicted = _written_predictions(prediction, reference, scope)
        spans = [(n, bar) for n, bar in rows if n.duration and not n.release_ambiguous]
        for desk, identity in ((False, "section"), (True, "desk")):
            for span, extent, actual in ((False, "onset", rows), (True, "span", spans)):
                result[f"{scope}_{identity}_{extent}"] = _exact_counts(
                    (_predicted_key(n, scope, desk, span) for n in predicted),
                    (_reference_key(n, bar, scope, desk, span) for n, bar in actual),
                )
    elapsed = result["elapsed_section_onset"]["reference"]
    nominal = result["nominal_absolute_section_onset"]["reference"]
    corroborated = result["corroborated_absolute_section_onset"]["reference"]
    result["written_coverage"] = {
        "score_midi_layout_supported": reference.midi.diagnostics.get(
            "score_midi_layout_supported", True
        ),
        "reference_attacks": elapsed,
        "reference_unambiguous_positive_spans": result["elapsed_section_span"]["reference"],
        "reference_nominal_bar_attacks": nominal,
        "reference_corroborated_bar_attacks": corroborated,
        "reference_attacks_without_nominal_bar": elapsed - nominal,
        "reference_attacks_without_corroborated_bar": elapsed - corroborated,
        "presentation": "Exact MIDI playback ticks and a separately audited measure grid",
    }
    result["prediction_xml_diagnostics"] = prediction.diagnostics if prediction is not None else {}
    return result


def grade_musicxml(
    path, reference: ChamberReference, *, part_map: Mapping[str, tuple[int, int]] | None = None
):
    """Score only notes present in the exported concert-pitch MusicXML."""
    if path is None:
        return grade_written(None, reference)
    mapping = reference.part_map if part_map is None else part_map
    tree = _tree(path)
    if tree.find(".//attributes/transpose") is not None:
        raise ValueError("Chamber grading requires concert-pitch MusicXML without transposition")
    ids = {p.attrib["id"] for p in tree.findall("part")}
    missing = ids - mapping.keys()
    if missing:
        raise ValueError(f"Provide a part map for predicted MusicXML IDs {sorted(missing)}")
    prediction = read_musicxml(path, {key: mapping[key] for key in ids}, concert_pitch=True)
    return grade_written(prediction, reference)


def _flatten(report):
    return {k: v for k, v in report.items() if isinstance(v, Mapping) and "f1" in v}


def _bootstrap(values, draws, seed):
    means = np.mean(values)
    indices = np.random.default_rng(seed).integers(len(values), size=(draws, len(values)))
    lo, hi = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
    return float(means), [float(lo), float(hi)]


def _per_work(metric, by_work, sample, other=None):
    counts = {}
    for work, ids in by_work.items():
        supported = [
            i
            for i in ids
            if sample[i][metric]["reference"] or not metric.startswith(NOTATION_SCOPES)
        ]
        if supported:
            values = [sample[i][metric]["f1"] for i in supported]
            if other is not None:
                values = [
                    v - other[i][metric]["f1"] for v, i in zip(values, supported, strict=True)
                ]
            counts[work] = (float(np.mean(values)), len(supported))
    return counts


def _work_summary(values, draws, seed):
    if not values:
        return {"mean_f1": None, "ci95": None, "works": 0, "recordings": 0}
    mean, bounds = _bootstrap(np.array([v[0] for v in values.values()]), draws, seed)
    return {
        "mean_f1": mean,
        "ci95": bounds,
        "works": len(values),
        "recordings": sum(v[1] for v in values.values()),
    }


def summarize_panel(per_recording, rows, *, control=None, bootstrap=20000, seed=6251):
    """Average recordings within work, then works equally with a work bootstrap."""
    if bootstrap <= 0:
        raise ValueError("Bootstrap draw count must be positive")
    by_work = defaultdict(list)
    ids = set()
    for row in rows:
        i = row["id"]
        if i in ids:
            raise ValueError(f"Duplicate grading record {i}")
        by_work[row["work"]].append(i)
        ids.add(i)
    if not ids or ids != set(per_recording) or (control is not None and set(control) != ids):
        raise ValueError("Each declared recording requires one grade, including failures")
    by_work = dict(sorted(by_work.items()))
    sample = {i: _flatten(per_recording[i]) for i in ids}
    metrics = sorted(next(iter(sample.values())))
    other = {i: _flatten(control[i]) for i in ids} if control is not None else None
    if not metrics or any(sorted(v) != metrics for v in sample.values()):
        raise ValueError("Grading records must report the same metrics")
    if other is not None and (
        any(sorted(v) != metrics for v in other.values())
        or any(
            sample[i][key]["reference"] != other[i][key]["reference"]
            for i in ids
            for key in metrics
        )
    ):
        raise ValueError("Paired comparison must use identical metrics and reference counts")
    result = {
        "bootstrap_draws": bootstrap,
        "bootstrap_seed": seed,
        "pooled": {},
        "work_balanced": {},
        "per_work": {w: {} for w in by_work},
    }
    if other is not None:
        result["paired_work_differences"] = {}
    for key in metrics:
        values = _per_work(key, by_work, sample)
        result["pooled"][key] = tally(
            *(
                sum(r[key][k] for r in sample.values())
                for k in ("correct", "predicted", "reference")
            )
        )
        result["work_balanced"][key] = _work_summary(values, bootstrap, seed)
        for work, (f1, n) in values.items():
            result["per_work"][work][key] = {"f1": f1, "recordings": n}
        if other is not None:
            diff = _per_work(key, by_work, sample, other)
            result["paired_work_differences"][key] = _work_summary(diff, bootstrap, seed)
    return result
