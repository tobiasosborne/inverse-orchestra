import hashlib
import random
import xml.etree.ElementTree as ET
from collections import Counter

import mido
import pytest
from pypdf import PdfReader

from symphony.engraving import (
    AuditError,
    Transposition,
    audit_midi,
    audit_musicxml,
    audit_publication,
    publish,
    score_hash,
    spell_concert,
    write_midi,
    write_musicxml,
)
from symphony.engraving.rhythm import Chord, bar_tokens
from symphony.score import Attack, Bar, Chair, Score, Written


@pytest.fixture
def excerpt():
    bars = (
        Bar(0, 8, 4, 4, -2),
        Bar(8, 104, 4, 4, -2),
        Bar(104, 176, 6, 8, -3, "minor"),
        Bar(176, 248, 6, 8, -3, "minor"),
        Bar(248, 320, 6, 8, -3, "minor"),
        Bar(320, 380, 5, 8, 7),
        Bar(380, 403, 5, 8, 7),
    )
    rows = (
        (16, 1, 84, 0, 8, 1, False),
        (2, 1, 61, 8, 16, 1, False),
        (2, 1, 61, 16, 24, 1, False),
        (2, 1, 64, 24, 32, 1, False),
        (2, 1, 68, 24, 32, 1, True),
        (2, 1, 71, 23, 36, 7, False),
        (2, 1, 65, 92, 116, 1, True),
        (2, 2, 61, 8, 16, 1, False),
        (2, 2, 72, 56, 68, 10, True),
        (2, 2, 62, 320, 332, 1, False),
        (2, 2, 61, 380, 403, 2, False),
        (4, 1, 53, 12, 72, 1, False),
        (5, 1, 74, 320, 380, 2, False),
        (18, 1, 36, 176, 200, 1, False),
        (18, 1, 49, 176, 200, 1, True),
        (11, 1, 43, 320, 392, 1, False),
    )
    attacks = []
    written = []
    for i, (section, desk, pitch, start, stop, voice, detached) in enumerate(rows):
        # Two written re-attacks overlap in the acoustic evidence.
        seconds = 0.1 + start / 48, 0.15 + stop / 48
        attacks.append(Attack(*seconds, pitch, Chair(section, desk), 57 + i, 0.9, 0.7))
        written.append(Written(i, start, stop, voice, detached))
    # An unselected detector observation must never leak into an edition.
    attacks.append(Attack(1.0, 1.1, 90, Chair(0, 3), 101, 0.4, 0.4))
    clock = ((0, 0.12), (21, 0.53), (104, 2.25), (248, 5.1), (380, 8.0), (403, 8.44))
    return Score(bars, clock, tuple(attacks), tuple(reversed(written)))


def _pitch_in(node):
    p = node.find("pitch")
    return p.findtext("step"), int(p.findtext("alter", "0")), int(p.findtext("octave"))


def test_concert_and_transposed_xml(excerpt, tmp_path):
    paths = [tmp_path / name for name in ("concert.musicxml", "written.musicxml")]
    for written, path in enumerate(paths):
        write_musicxml(excerpt, path, written=written)
        report = audit_musicxml(excerpt, path, written=written)
        assert report["attacks"] == 16
        assert report["parts"] == 7
        assert report["measures"] == 7
        assert report["tied_and_untied_segments"] > 16
        assert report["tempo_changes"] == 5

    concert, written = (ET.parse(path) for path in paths)
    assert concert.find("defaults/concert-score") is not None
    assert not concert.findall(".//transpose")
    assert not concert.findall(".//clef-octave-change")
    assert len(concert.findall(".//part-list/score-part")) == 7
    assert concert.findtext(".//score-part[@id='S02D02']/part-name") == "Clarinet II"
    assert concert.find(".//part[@id='S00D03']") is None
    first = ".//part[@id='S16D01']/measure[@number='0']"
    assert _pitch_in(concert.find(first + "/note[pitch]")) == ("C", 0, 6)
    assert _pitch_in(written.find(first + "/note[pitch]")) == ("C", 0, 5)
    assert written.findtext(first + "/attributes/transpose/octave-change") == "1"
    bass = ".//part[@id='S11D01']"
    assert _pitch_in(concert.find(bass + "/measure/note[pitch]")) == ("G", 0, 2)
    assert _pitch_in(written.find(bass + "/measure/note[pitch]")) == ("G", 0, 3)
    assert written.findtext(bass + "/measure/attributes/transpose/octave-change") == "-1"
    for chair, semitones, scale_steps in (
        ("S02D01", -2, -1),
        ("S04D01", -7, -4),
        ("S05D01", -2, -1),
    ):
        base = f".//part[@id='{chair}']/measure/attributes/transpose"
        assert written.findtext(base + "/chromatic") == str(semitones)
        assert written.findtext(base + "/diatonic") == str(scale_steps)
    # Transposing C-sharp major for B-flat clarinet gives E-flat major.
    assert (
        written.findtext(".//part[@id='S02D02']/measure[@number='5']/attributes/key/fifths") == "-3"
    )
    assert (
        written.findtext(".//part[@id='S18D01']/measure/note/instrument[@id='S18D01-K036']") == ""
    )
    tail = ".//part[@id='S02D02']/measure[@number='6']"
    assert concert.find(tail).get("implicit") == "yes"
    assert concert.findtext(first + "/note[pitch]/duration") == "8"
    assert concert.findtext(first + "/note[pitch]/type") == "eighth"
    assert concert.findtext(first + "/note[pitch]/time-modification/actual-notes") == "3"


def test_part_xml_override_and_rest_compaction(excerpt, tmp_path):
    chair = Chair(2, 2)
    overrides = {chair: Transposition("in A", -2, -3)}
    path = tmp_path / "clarinet.musicxml"
    write_musicxml(
        excerpt, path, written=True, chair=chair, transpositions=overrides, rehearsal_interval=0
    )
    audit = audit_musicxml(excerpt, path, written=True, chair=chair, transpositions=overrides)
    assert audit["attacks"] == 4
    assert audit["multiple_rests"] == 1
    tree = ET.parse(path)
    assert tree.findtext(".//transpose/chromatic") == "-3"
    assert tree.findtext(".//multiple-rest") == "3"
    assert len(tree.findall(".//measure")) == 7
    assert (
        sum(m.find("note/rest[@measure='yes']") is not None for m in tree.findall(".//measure"))
        == 4
    )


@pytest.mark.parametrize(
    "mutation", ["bars", "chairs", "voices", "pitch", "value", "ties", "octave"]
)
def test_musicxml_audit_detects_false_agreement(excerpt, tmp_path, mutation):
    path = tmp_path / "concert.musicxml"
    write_musicxml(excerpt, path)
    tree = ET.parse(path)
    first = tree.find("part[@id='S02D01']")
    second = tree.find("part[@id='S02D02']")
    if mutation == "bars":
        first.find("measure[@number='1']").set("number", "2")
        problem = "measure number"
    elif mutation == "chairs":
        a = list(first)
        b = list(second)
        first[:] = b
        second[:] = a
        problem = "Wrong empty measures"
    elif mutation == "voices":
        for voice in first.findall(".//measure/note/voice"):
            voice.text = "7" if voice.text == "1" else "1"
        problem = "written attacks"
    elif mutation == "pitch":
        p = first.find(".//note/pitch")
        assert p.findtext("step") == "D" and p.findtext("alter") == "-1"
        p.find("step").text = "C"
        p.find("alter").text = "1"
        problem = "written attacks"
    elif mutation == "value":
        first.find(".//note[pitch]/type").text = "quarter"
        problem = "Inexact note value"
    elif mutation == "ties":
        first.find(".//tie").set("type", "unexpected")
        problem = "Wrong ties"
    else:
        piccolo = tree.find("part[@id='S16D01']")
        t = ET.SubElement(piccolo.find("measure/attributes"), "transpose")
        ET.SubElement(t, "chromatic").text = "0"
        ET.SubElement(t, "octave-change").text = "1"
        piccolo.find("measure/note[pitch]/pitch/octave").text = "5"
        problem = "Wrong transposition"
    tree.write(path)
    with pytest.raises(AuditError, match=problem):
        audit_musicxml(excerpt, path)


def test_midi_uses_concert_pitches_and_both_clocks(excerpt, tmp_path):
    for playback, name in ((False, "notation.mid"), (True, "acoustic.mid")):
        path = write_midi(excerpt, tmp_path / name, playback=playback)
        report = audit_midi(excerpt, path, playback=playback)
        assert report["attacks"] == 16
        assert report["chair_tracks"] == (8 if playback else 7)
        assert report["tempo_changes"] == (1 if playback else 5)
        assert report["maximum_clock_error_seconds"] < 0.00006
        parsed = mido.MidiFile(path, charset="utf-8")
        bass = next(track for track in parsed.tracks if "S11D01" in track.name)
        piccolo = next(track for track in parsed.tracks if "S16D01" in track.name)
        assert [msg.note for msg in bass if msg.type == "note_on"] == [43]
        assert [msg.note for msg in piccolo if msg.type == "note_on"] == [84]
        assert all("S00D03" not in track.name for track in parsed.tracks)


@pytest.mark.parametrize("mutation", ["port", "pitch", "clock"])
def test_midi_audit_detects_invalid_playback(excerpt, tmp_path, mutation):
    path = write_midi(excerpt, tmp_path / "score.mid")
    mid = mido.MidiFile(path, charset="utf-8")
    clarinets = [t for t in mid.tracks if "Clarinet" in t.name]
    target = clarinets[1]
    if mutation == "port":
        chan = next(msg.channel for msg in clarinets[0] if msg.type == "program_change")
        for event in target:
            if not event.is_meta:
                event.channel = chan
        problem = "Shared MIDI port/channel"
    elif mutation == "pitch":
        for msg in target:
            if msg.type.startswith("note_"):
                msg.note += 1
        problem = "MIDI attacks"
    else:
        tempi = [msg for msg in mid.tracks[0] if msg.type == "set_tempo"]
        tempi[1].tempo += 100
        problem = "Wrong MIDI tempo"
    mid.save(path)
    with pytest.raises(AuditError, match=problem):
        audit_midi(excerpt, path)


def test_spell_concert_key_and_mode():
    assert spell_concert(61, -2, "major") == ("D", -1, 4)
    assert spell_concert(61, 7, "major") == ("C", 1, 4)
    assert spell_concert(65, 6, "major") == ("E", 1, 4)
    assert spell_concert(68, 0, "minor") == ("G", 1, 4)
    assert spell_concert(59, -7, "major") == ("C", -1, 4)
    letter = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    for fifths in range(-7, 8):
        for mode in ("major", "minor"):
            for pitch in range(128):
                step, alter, octave = spell_concert(pitch, fifths, mode)
                assert 12 * (octave + 1) + letter[step] + alter == pitch


def test_arbitrary_tick_grid_preserves_rhythm():
    random_ = random.Random(72)
    for denominator in (1, 2, 4, 8, 16, 32):
        for numerator in (1, 3, 4, 6, 7):
            full = 96 * numerator // denominator
            for pickup in (False, True):
                length = random_.randrange(1, full) if pickup else full
                bar = Bar(0, length, numerator, denominator)
                cuts = (0, *sorted(random_.sample(range(1, length), min(20, length - 1))), length)
                chords = tuple(Chord(a, b, ()) for a, b in zip(cuts[::2], cuts[1::2]))
                tokens = list(bar_tokens(chords, bar, pickup=pickup))
                assert tokens[0].start == 0 and tokens[-1].stop == length
                assert [token.stop for token in tokens[:-1]] == [
                    token.start for token in tokens[1:]
                ]
                assert all(token.stop - token.start == token.value.ticks for token in tokens)
                assert Counter((t.chord.start, t.chord.stop) for t in tokens if t.chord).keys() == {
                    (chord.start, chord.stop) for chord in chords
                }


def test_complete_publication(excerpt, tmp_path):
    pytest.importorskip("lilypond")
    score_path = tmp_path / "score.json"
    excerpt.save(score_path)
    digest = hashlib.sha256(score_path.read_bytes()).hexdigest()
    assert score_hash(excerpt) == digest
    output = tmp_path / "edition"
    report = publish(
        excerpt,
        output,
        title="Suite for test orchestra",
        subtitle="Two desks",
        composer="Test",
        workers=2,
        rehearsal_interval=0,
        part_musicxml=True,
    )
    assert report["score_sha256"] == digest
    assert report["audits"]["conductor.pdf"]["pages"] == 1
    assert report["audits"]["parts/S02D02.pdf"]["warnings"] == []
    assert "Clarinet II in B♭ [S02D02]" == PdfReader(output / "parts/S02D02.pdf").metadata.subject
    assert "R1*216/96" in (output / "sources/parts/S02D02.ly").read_text()
    assert audit_publication(excerpt, output) == report
    assert hashlib.sha256(score_path.read_bytes()).hexdigest() == digest
    with (output / "playback.mid").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(AuditError, match="hash mismatch"):
        audit_publication(excerpt, output)
