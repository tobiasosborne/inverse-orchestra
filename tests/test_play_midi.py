"""Asset-free MIDI scheduling, routing and actual local stereo playback."""

import json
from hashlib import sha256
from io import BytesIO

import mido
import numpy as np
import pytest
import soundfile as sf

from scripts.play_midi import main, play
from symphony.midi_performance import example_midi, read_midi, render
from symphony.midi_performance.render import PROFILES, RATE

message, meta = mido.Message, mido.MetaMessage


def smf(*tracks, kind=1, ppq=480):
    midi = mido.MidiFile(type=kind, ticks_per_beat=ppq)
    for data in tracks:
        midi.add_track().extend(data)
    buf = BytesIO()
    midi.save(file=buf)
    return buf.getvalue()


def program(number=40, channel=0, time=0):
    return message("program_change", program=number, channel=channel, time=time)


def on(key=60, dt=0, channel=0, velocity=81):
    return message("note_on", channel=channel, note=key, time=dt, velocity=velocity)


def off(key=60, dt=120, channel=0):
    return message("note_off", channel=channel, note=key, time=dt)


def cc(number, value, dt=0):
    return message("control_change", control=number, value=value, time=dt)


def test_tempo_change_inside_note_global_program_and_zero_velocity_release():
    data = smf(
        [
            program(41),
            meta("set_tempo", time=480, tempo=1_000_000),
            meta("set_tempo", time=240, tempo=250_000),
            meta("end_of_track", time=960),
        ],
        [
            on(60, 240),
            program(40, time=240),
            on(65),
            on(60, 480, velocity=0),
            off(65, 240),
        ],
    )
    song = read_midi(data)
    assert song.source_sha256 == sha256(data).hexdigest()
    assert song.ppq == 480
    a, b = song.events
    assert (a.track, a.channel, a.program, a.chair.part.name) == (1, 1, 41, "Viola")
    assert (a.start_tick, a.end_tick, a.start_s, a.end_s) == (240, 960, 0.25, 1.125)
    assert (b.program, b.chair.part.name, b.start_s, b.end_s) == (40, "Violin", 0.5, 1.25)
    assert song.seconds == 1.5
    assert song.ignored == {"release_velocity": 1}


def test_pedal_repetition_chord_and_release_order():
    song = read_midi(
        smf(
            [
                program(46),
                cc(64, 127),
                on(41),
                on(60),
                off(60),
                on(60),
                off(41),
                off(60),
                cc(64, 0, 120),
            ],
            kind=0,
        )
    )
    assert [(e.pitch, e.key_up_tick, e.end_tick) for e in song.events] == [
        (41, 240, 480),
        (60, 120, 480),
        (60, 360, 480),
    ]
    assert [e.chair.part.name for e in song.events] == ["Harp bass", "Harp", "Harp"]
    _, audit = render(song, backend="procedural")
    assert [e["lane"] for e in audit["events"]] == [0, 0, 1]


def test_two_ports_unison_same_channel_and_distinct_desks():
    data = smf(
        [program(), on(), off()],
        [meta("midi_port", port=3), program(), on(), off(dt=240)],
        [meta("midi_port", port=4), program(41), on(), off(dt=360)],
    )
    song = read_midi(data)
    assert [(n.port, n.channel, n.chair.code, n.end_s) for n in song.events] == [
        (0, 1, "S08D01", 0.125),
        (3, 1, "S08D02", 0.25),
        (4, 1, "S09D01", 0.375),
    ]


def test_conflicting_writers_need_mapping_and_overrides_are_exact():
    data = smf([program(40), on(70), off(70)], [program(41), on(), off()])
    with pytest.raises(ValueError, match="conflicting program writers"):
        read_midi(data)
    song = read_midi(data, parts=["0=Violin", "1:1=Viola"])
    assert [e.chair.part.name for e in song.events] == ["Violin", "Viola"]
    assert all(e.mapped for e in song.events)
    piano = smf([on(47), off(47), on(48), off(48), on(68, channel=2), off(68, channel=2)])
    song = read_midi(piano, parts=["0=Harp", "0:3=oboe"])
    assert [e.chair.part.name for e in song.events] == ["Harp bass", "Harp", "Oboe"]


@pytest.mark.parametrize(
    "rules,reason",
    [
        (["1:1=Viola"], "Unused"),
        (["0:0=Viola"], "Expected"),
        (["0:17=Viola"], "Expected"),
        (["0=Harp", "0=Violin"], "Duplicate"),
        (["0=Vibraphone"], "Unknown"),
    ],
)
def test_bad_override(rules, reason):
    with pytest.raises(ValueError, match=reason):
        read_midi(smf([program(), on(), off()]), parts=rules)


@pytest.mark.parametrize(
    "events,reason",
    [
        ([], "complete MIDI"),
        ([program(), off()], "orphan"),
        ([program(), on(), off(dt=0)], "nonpositive"),
        ([program(), on()], "Unreleased"),
        ([program(), cc(64, 67), on(), off()], "Unreleased"),
        ([program(), on(), on(dt=48), off(), off()], "retrigger"),
        ([program(), on(50), off(50)], "outside Violin"),
        ([on(), off()], "missing program"),
        ([program(48), on(), off()], "unsupported"),
        ([program(0), on(), off()], "unsupported"),
        ([on(42, channel=9), off(42, channel=9)], "percussion key"),
        ([message("pitchwheel", pitch=250)], "pitchwheel"),
        ([cc(0, 1)], "CC0"),
        ([message("sysex", data=(1, 2, 3))], "sysex"),
        ([meta("set_tempo", tempo=0)], "Zero or conflicting"),
        ([meta("set_tempo", tempo=400000), meta("set_tempo", tempo=501000)], "conflicting"),
        ([program(), on(), off(dt=1_000_000)], "exceeds"),
    ],
)
def test_unsupported_messages_are_not_dropped(events, reason):
    with pytest.raises(ValueError, match=reason):
        read_midi(smf(events))


def test_type_2_smpte_and_malformed_files():
    for data in (smf([], kind=2), smf([], ppq=-25), b"broken", smf([])[:-2], smf([]) + b"extra"):
        with pytest.raises(ValueError):
            read_midi(data)


def test_channel_10_and_split_organ():
    data = smf(
        [on(38, channel=9), off(38, channel=9), program(19), on(53), on(54), off(54), off(53)]
    )
    assert [n.chair.part.name for n in read_midi(data).events] == [
        "Percussion",
        "Organ bass",
        "Organ",
    ]


def test_example_generated_file_uses_ordinary_tempo_and_program_messages():
    data = example_midi()
    assert data == example_midi()
    score = read_midi(data)
    assert len(score.events) == 243
    assert score.messages["set_tempo"] == 36
    assert score.seconds == pytest.approx(mido.MidiFile(file=BytesIO(data)).length)
    assert {e.program for e in score.events if e.track == 1} == {68, 73}
    assert not any(e.mapped for e in score.events)


def test_volume_expression_and_ignored_controls():
    score = read_midi(
        smf(
            [
                program(73),
                cc(7, 95),
                cc(11, 84),
                cc(1, 32),
                cc(10, 48),
                on(),
                cc(11, 110, 60),
                off(),
            ]
        )
    )
    assert [p.gain for p in score.faders] == pytest.approx(
        [95 / 127, 95 * 84 / 127**2, 95 * 110 / 127**2]
    )
    assert score.ignored == {"CC1": 1, "CC10": 1, "release_velocity": 1}
    muted = read_midi(smf([program(), cc(7, 0), on(), off()]))
    with pytest.raises(ValueError, match="Muted gate"):
        render(muted, backend="procedural")


def test_actual_command_empty_banks_faithful_gates_and_bit_exact(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "input.mid"
    source.write_bytes(
        smf(
            [meta("set_tempo", time=480, tempo=600_000)],
            [program(48), on(72, 240), on(76), off(72, 480), on(72), off(76, 240), off(72, 240)],
        )
    )
    with pytest.raises(SystemExit) as failure:
        main([str(source), "--out", "bad", "--backend", "procedural"])
    assert failure.value.code == 2
    assert not (tmp_path / "bad").exists()
    assert "--part" in capsys.readouterr().err
    for folder in ("one", "two"):
        main([str(source), "--out", folder, "--part", "1:1=Violin", "--backend", "procedural"])
        assert "no_library_bank_configured" in capsys.readouterr().out
    first = tmp_path / "one"
    for path in first.iterdir():
        assert path.read_bytes() == (tmp_path / "two" / path.name).read_bytes()
    receipt = json.loads((first / "receipt.json").read_text())
    events = json.loads((first / "events.json").read_text())
    assert receipt["input_sha256"] == sha256(source.read_bytes()).hexdigest()
    assert receipt["notes"] == len(events) == 3
    assert receipt["fallbacks"] == {"no_library_bank_configured": 3}
    assert receipt["assets"] == {}
    assert [e["lane"] for e in events] == [0, 1, 0]
    assert [(e["start_sample"], e["gate_end_sample"]) for e in events] == [
        (6000, 19200),
        (6000, 26400),
        (19200, 33600),
    ]
    for name, digest in receipt["sha256"].items():
        assert sha256((first / name).read_bytes()).hexdigest() == digest
    wave, sr = sf.read(first / "ensemble.wav")
    assert sr == RATE
    assert wave.shape == (round(5.4 * sr), 2)
    assert 0 < np.max(abs(wave)) < 0.881
    assert np.sqrt(np.mean(wave**2)) == pytest.approx(receipt["rms"], abs=2e-7)
    assert np.isclose(receipt["rms"], 0.074) or np.isclose(receipt["peak"], 0.88)
    assert np.max(abs(wave[:5500])) < 1e-6
    assert np.any(wave[6100:19000])
    assert sf.info(first / "ensemble.wav").subtype == "PCM_24"
    with pytest.raises(FileExistsError):
        play(source, first)


def test_broken_assets_fail_before_output(tmp_path, monkeypatch):
    import importlib

    engine = importlib.import_module("symphony.midi_performance.render")
    monkeypatch.setattr(engine, "ROOT", tmp_path)
    profile = tmp_path / "runs/visiting/profiles/amsterdam-full.json"
    profile.parent.mkdir(parents=True)
    profile.write_text("{}")
    source = smf([program(), on(), off()])
    assert "amsterdam" in PROFILES
    with pytest.raises(ValueError, match="SHA-256"):
        play(source, tmp_path / "bad-profile", profile="amsterdam", backend="procedural")
    with pytest.raises(ValueError, match="Missing local"):
        play(source, tmp_path / "no-bank")
    assert not (tmp_path / "bad-profile").exists()
    assert not (tmp_path / "no-bank").exists()


def test_unusual_ppq_preserves_non_grid_timing():
    ppq = 1001
    song = read_midi(
        smf(
            [meta("set_tempo", tempo=516087, time=7), meta("set_tempo", tempo=603019, time=199)],
            [program(68), on(68, 13), off(68, 777)],
            ppq=ppq,
        )
    )
    (note,) = song.events
    assert note.start_s == (7 * 500000 + 6 * 516087) / (ppq * 1_000_000)
    assert note.end_s == (7 * 500000 + 199 * 516087 + 584 * 603019) / (ppq * 1_000_000)
    _, audit = render(song, backend="procedural")
    (row,) = audit["events"]
    assert row["duration_s"] == note.end_s - note.start_s
    assert row["gate_end_sample"] == round(note.end_s * RATE)


def test_gm_reset_and_real_releases_required():
    reset = message("sysex", data=(126, 127, 9, 1))
    score = read_midi(smf([reset, program(), on(), off(), cc(123, 0)]))
    assert len(score.events) == 1
    with pytest.raises(ValueError, match="reset"):
        read_midi(smf([program(), reset, on(), off()]))
    with pytest.raises(ValueError, match="CC123"):
        read_midi(smf([program(), on(), cc(123, 0, 120)]))


def test_expression_changes_during_held_notes(monkeypatch):
    # Compare dry music before the room and remove the final global gain.
    import importlib

    engine = importlib.import_module("symphony.midi_performance.render")
    monkeypatch.setattr(engine, "perform", lambda buses, settings: buses.sum(axis=0))

    def take(expression):
        score = read_midi(smf([program(68), on(68), cc(11, expression, 480), off(68, 480)]))
        y, audit = render(score, backend="procedural")
        return y / audit["gain"]

    full, soft = take(127), take(48)
    np.testing.assert_allclose(full[:11000], soft[:11000], atol=2e-7)
    np.testing.assert_allclose(full[13000:22000] * 48 / 127, soft[13000:22000], atol=2e-7)


def test_each_supported_chair_produces_a_wave_without_any_assets():
    from orchestra.parts import PARTS, PERC

    tracks = []
    for i, part in enumerate(PARTS):
        channel = 9 if i == PERC else 0
        key = 38 if i == PERC else (part.high + part.low) // 2
        tracks.append(
            [
                meta("midi_port", port=i),
                program(part.gm, channel),
                on(key, channel=channel),
                off(key, channel=channel),
            ]
        )
    score = read_midi(smf(*tracks))
    assert [e.chair.section for e in score.events] == list(range(len(PARTS)))
    y, record = render(score, backend="procedural")
    assert set(record["voices"]) == {"fallback/" + p.name for p in PARTS}
    assert np.isfinite(y).all() and np.any(y)


def test_other_track_patch_and_binary_pedal_share_the_port_channel():
    song = read_midi(
        smf(
            [program(40), on(60), off(60), on(65, 120), off(65)],
            [cc(64, 64, 60), program(41, time=60), cc(64, 63, 120)],
        )
    )
    old, new = song.events
    assert (old.track, old.chair.part.name, old.key_up_tick, old.end_tick) == (
        0,
        "Violin",
        120,
        240,
    )
    assert (new.track, new.chair.part.name, new.start_tick, new.end_tick) == (0, "Viola", 240, 360)


def test_control_ramp_is_interrupted_by_the_next_change():
    from symphony.midi_performance.render import _fader

    gain = _fader({0: 0.5, 240: 0.0, 300: 1.0}, 500)
    assert gain[0] == gain[240] == 0.5
    assert 0 < gain[300] == gain[299] < 0.5
    assert gain[418] < gain[419] == gain[-1] == 1.0


@pytest.mark.parametrize("data", [b"\x90\x80\x51", b"\x90\x3c\x80"])
def test_invalid_wire_data_does_not_get_clipped(data):
    good = smf([program(), on(), off()])
    malformed = good.replace(b"\x90\x3c\x51", data, 1)
    assert malformed != good
    with pytest.raises(ValueError, match="Malformed"):
        read_midi(malformed)
