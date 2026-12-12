import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest
from pypdf import PdfReader

from scripts.expression_review import controls
from symphony.engraving import (
    AuditError,
    audit_musicxml,
    audit_publication,
    publish,
    write_musicxml,
)
from symphony.expression import (
    ExpressionConfig,
    ExpressionPlan,
    infer_expression,
    playback_contours,
    validate_expression,
)
from symphony.score import PPQ, Attack, Bar, Chair, Score, Written

_PROFILE = (
    50,
    50,
    51,
    49,
    48,
    53,
    59,
    64,
    70,
    76,
    82,
    86,
    87,
    86,
    87,
    86,
    85,
    82,
    78,
    73,
    68,
    63,
    56,
    50,
    49,
    50,
    49,
    48,
)


def _score(velocities=_PROFILE, *, chords=False, articulation=False, switches=False):
    stop = len(velocities) * PPQ
    meter = 4 if len(velocities) % 4 == 0 else len(velocities)
    bars = tuple(Bar(first, first + meter * PPQ, meter, 4) for first in range(0, stop, meter * PPQ))
    attacks, written = [], []
    for beat, velocity in enumerate(velocities):
        x = beat * PPQ
        begin = 0.19 + beat * 0.5
        sections = (2, 8) if not switches or beat < len(velocities) // 2 else (1, 10)
        for i, section in enumerate(sections):
            pitches = (62 + i * 10, 65 + i * 10) if chords else (62 + i * 10,)
            for pitch in pitches:
                chair = Chair(section)
                attacks.append(Attack(begin, begin + 0.48, pitch, chair, velocity, 0.9, 0.8))
                detached = articulation and beat < len(velocities) // 2
                written.append(Written(len(attacks) - 1, x, x + PPQ, 1, detached))
    clock = ((0, 0.19), (stop, 0.19 + len(velocities) * 0.5))
    return Score(bars, clock, tuple(attacks), tuple(written))


def test_expression_is_score_bound_and_replayable(tmp_path):
    score = _score()
    plan = infer_expression(score)
    validate_expression(score, plan, replay=True)
    assert {h.direction for h in plan.hairpins} == {"crescendo", "diminuendo"}
    assert {d.level for d in plan.dynamics} >= {"p", "f"}
    assert {mark.chair for mark in (*plan.dynamics, *plan.hairpins)} == {"S02D01", "S08D01"}
    assert all(len(e.consensus_sections) == 2 for e in plan.supports)
    assert all(e.texture_overlap == 1 and e.density_ratio == 1 for e in plan.supports)
    path = tmp_path / "expression.json"
    plan.save(path)
    assert ExpressionPlan.load(path) == plan
    with pytest.raises(FileExistsError):
        plan.save(path)
    with pytest.raises(ValueError, match="different score"):
        validate_expression(_score(chords=True), plan)
    fake = replace(plan, diagnostics=(*plan.diagnostics, ("unrecorded", 9)))
    with pytest.raises(ValueError, match="do not reproduce"):
        validate_expression(score, fake, replay=True)


def test_only_independent_temporal_samples_vote():
    single = infer_expression(_score())
    double = infer_expression(_score(chords=True))
    assert single.dynamics == double.dynamics and single.hairpins == double.hairpins
    assert single.supports == double.supports
    assert dict(single.diagnostics)["independent_temporal_samples"] == len(_PROFILE)
    assert (
        dict(double.diagnostics)["eligible_attacks"]
        == 2 * dict(single.diagnostics)["eligible_attacks"]
    )


@pytest.mark.parametrize(
    ("score", "reason"),
    [
        (_score((56,) * 8), "wedge_small_velocity_change"),
        (_score((50, 50, 50, 74, 74, 74)), "wedge_abrupt_velocity_step"),
        (_score((50, 53, 59, 65, 71, 77), switches=True), "wedge_neighbor_support"),
        (_score((50, 53, 59, 65, 71, 77), articulation=True), "wedge_articulation_change"),
    ],
)
def test_abstains_on_confounds(score, reason):
    plan = infer_expression(score)
    validate_expression(score, plan)
    assert not plan.hairpins
    assert dict(plan.diagnostics)[reason] > 0


def test_controls_and_bounded_playback():
    score = _score()
    plan = infer_expression(score)
    evidence = controls(score, ExpressionConfig(), replicates=3)
    assert evidence["controls"]["constant"][0]["part_wedges"] == 0
    assert evidence["controls"]["constant"][0]["part_dynamics"] == 0
    assert evidence["original"]["part_wedges"] > 0
    contours = playback_contours(score, plan, limit_db=1.5)
    assert len(contours) == len(plan.hairpins)
    assert all(abs(c.final_gain_db) <= 1.5 for c in contours)
    assert all(c.gain_change(c.stop, c.stop + PPQ) == 0 for c in contours)
    assert all(c.gain_change(c.start, c.stop) == c.final_gain_db for c in contours)
    assert any(c.final_gain_db > 0 for c in contours)
    assert any(c.final_gain_db < 0 for c in contours)


@pytest.mark.parametrize("modification", ["level", "direction", "stop"])
def test_independent_xml_direction_audit(tmp_path, modification):
    score = _score()
    plan = infer_expression(score)
    path = write_musicxml(score, tmp_path / "edited.musicxml", written=True, expression=plan)
    report = audit_musicxml(score, path, written=True, expression=plan)
    assert report["editorial_dynamics"] == len(plan.dynamics)
    assert report["editorial_hairpins"] == len(plan.hairpins)
    with pytest.raises(AuditError, match="editorial"):
        audit_musicxml(score, path, written=True)

    tree = ET.parse(path)
    if modification == "level":
        dynamic = tree.find(".//dynamics")
        dynamic[0].tag = "mp" if dynamic[0].tag != "mp" else "f"
        message = "editorial dynamics"
    elif modification == "direction":
        wedge = tree.find(".//wedge[@type='crescendo']")
        wedge.set("type", "diminuendo")
        message = "editorial wedges"
    else:
        measure = next(
            x for x in tree.findall(".//measure") if x.find(".//wedge[@type='stop']") is not None
        )
        direction = next(
            x for x in measure.findall("direction") if x.find(".//wedge[@type='stop']") is not None
        )
        measure.remove(direction)
        message = "editorial wedge"
    tree.write(path)
    with pytest.raises(AuditError, match=message):
        audit_musicxml(score, path, written=True, expression=plan)


def test_opt_in_publication_preserves_both_midi_files(tmp_path):
    score = _score()
    plan = infer_expression(score)
    baseline = tmp_path / "baseline"
    expressive = tmp_path / "expressive"
    plain = publish(score, baseline, pdf=False)
    annotated = publish(score, expressive, pdf=False, part_musicxml=True, expression=plan)
    assert plain["format"] != annotated["format"]
    assert "expression" not in plain
    assert annotated["expression"]["hairpins"] == len(plan.hairpins)
    for file in ("score.mid", "playback.mid"):
        assert plain["files_sha256"][file] == annotated["files_sha256"][file]
    assert audit_publication(score, baseline) == plain
    assert audit_publication(score, expressive) == annotated


def test_pinned_publication_checks_replayed_counts_and_files(tmp_path):
    score = _score()
    dest = tmp_path / "volume"
    report = publish(score, dest, pdf=False)
    audit = dest / "audit.json"
    original = audit.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    assert audit_publication(score, dest, expected_audit_sha256=digest) == report

    report["audits"]["concert.musicxml"]["attacks"] += 1
    audit.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(AuditError, match="audit.json hash mismatch"):
        audit_publication(score, dest, expected_audit_sha256=digest)
    with pytest.raises(AuditError, match="Stored audit differs for concert.musicxml"):
        audit_publication(score, dest)
    audit.write_bytes(original)

    extra = dest / "parts" / "audit.json"
    extra.parent.mkdir()
    extra.write_text("{}", encoding="utf-8")
    with pytest.raises(AuditError, match="declared file set"):
        audit_publication(score, dest, expected_audit_sha256=digest)


def test_expressive_pdf_and_attested_page_counts(tmp_path):
    pytest.importorskip("lilypond")
    score = _score()
    dest = tmp_path / "volume"
    plan = infer_expression(score)
    state = publish(score, dest, expression=plan)
    assert not state["audits"]["conductor.pdf"]["warnings"]
    text = PdfReader(dest / "parts/S02D01.pdf").pages[0].extract_text()
    assert "Editorial dynamics and hairpins" in text
    assert audit_publication(score, dest) == state
    raw = dest / "audit.json"
    state["audits"]["conductor.pdf"]["pages"] += 1
    raw.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(AuditError, match="Wrong stored PDF count"):
        audit_publication(score, dest)
