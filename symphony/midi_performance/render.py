"""Schedule supplied gates, then use the player models and six Visiting studio buses."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from experiments.cantabile import Cantabile, Line, Player, Tone
from experiments.cantabile.play import DIGEST as VOICE_DIGEST
from experiments.colours import Colours
from experiments.provenance import file_sha256
from experiments.visiting import Profile, perform
from experiments.visiting.model import GROUPS, RATE
from experiments.visiting.play import SEED, group, place
from symphony.performance import (
    AcousticBackend,
    PerformanceConfig,
    RenderToggles,
    ScheduledEvent,
    TransitionSpec,
    VoiceResolution,
    build_chair_players,
)
from symphony.performance.synth import render_event_audio

from .midi import Performance

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    "amsterdam": "bd80b953d5ca2683c1f406f5818ae600bf527d9cc66f785161e9ec3bab446807",
    "dupage": "ec6f7d02749da3a6f9838e4acec0a3e53d9a6789295a5364bdfae3d8d9120eec",
}
COLOURS = {
    "runs/colours/bank/pitched.npz": "1b0ed1a909057fc23cbe22afc87a051189d62827ee82abc5be084bcabad810e3",
    "runs/colours/bank/drums.npz": "9cb021c97bb67bd44f5d666b042585257fc50be51e1e84850c8fc3ea0fac5dc1",
}
VOICE = "runs/cantabile/bank/voice.npz"
TAIL_S = 4.0


def _verify(pins):
    for name, digest in pins.items():
        path = ROOT / name
        if not path.is_file():
            raise ValueError(
                f"Missing local {name}. For asset-free playback use --profile neutral --backend procedural"
            )
        if file_sha256(path) != digest:
            raise ValueError(f"Unexpected SHA-256 for {name}")


def _models(profile, backend, groups):
    if profile not in (*PROFILES, "neutral") or backend not in ("library", "procedural"):
        raise ValueError("Invalid playback profile or backend")
    pins = {}
    if profile != "neutral":
        path = f"runs/visiting/profiles/{profile}-full.json"
        pins[path] = PROFILES[profile]
    band = backend == "library" and bool(groups - {4})
    voice = backend == "library" and 4 in groups
    if band:
        pins.update(COLOURS)
    if voice:
        pins[VOICE] = VOICE_DIGEST
    _verify(pins)
    settings = Profile() if profile == "neutral" else Profile.load(ROOT / path)
    options = {"a4_hz": settings.a4_hz, "sample_rate": RATE}
    instruments = (
        Colours(ROOT / "runs/colours/bank", **options) if band else AcousticBackend(**options)
    )
    singer = Cantabile(ROOT / VOICE, **options) if voice else None
    return settings, instruments, singer, pins


def _lanes(events):
    """Split chords and pedalled overlaps into independent monophonic lines."""
    lanes = []
    for e in events:
        available = [line for line in lanes if line[-1].end_tick <= e.start_tick]
        if available:
            line = min(available, key=lambda a: (-a[-1].end_tick, abs(a[-1].pitch - e.pitch)))
            line.append(e)
        elif len(lanes) < 128:
            lanes.append([e])
        else:
            raise ValueError(f"Over 128 concurrent pitches on {e.chair.code}")
    return lanes


def _fader(changes, n):
    """Channel gain changes take 5 ms, initial levels apply from sample zero."""
    if not changes:
        return None
    gain = np.ones(n, np.float32)
    left, previous = 0, 1.0
    for at, level in changes.items():
        gain[left:at] = previous
        left = min(n, at + round(0.005 * RATE)) if at else 0
        if at:
            gain[at:left] = np.linspace(gain[at - 1], level, left - at)
        previous = level
    gain[left:] = previous
    return gain


def _join(old, new):
    # A touching gate permits a physical handoff. Preserve even the shortest explicit rest.
    if not old or not new or old.end_tick != new.start_tick or group(new.chair.section) >= 4:
        return TransitionSpec("phrase_start")
    interval = new.pitch - old.pitch
    width = min(0.040, 0.30 * (old.end_s - old.start_s), 0.30 * (new.end_s - new.start_s))
    if 1 <= abs(interval) <= 9:
        return TransitionSpec(
            "legato_slur", width, 2.4, -2.0 * interval, 0.12, prev_pitch=old.pitch
        )
    kind = "bow_change" if group(new.chair.section) < 2 else "rearticulate"
    return TransitionSpec(kind, width * 0.60, 5.0, bite_level=0.46, prev_pitch=old.pitch)


def _schedule(e, lane, actor, before, after):
    """Use source ticks for deterministic motion seeds, seconds for all playback times."""
    hold = e.end_s - e.start_s
    legato = before.kind == "legato_slur"
    return ScheduledEvent(
        event_key=f"{actor.player_id}@{e.start_tick}:{e.end_tick}:p{e.pitch}",
        player_id=actor.player_id,
        chair_code=e.chair.code,
        written_start=e.start_tick,
        written_stop=e.end_tick,
        voice=lane,
        lane=lane,
        pitch=e.pitch,
        onset_s=e.start_s,
        duration_s=hold,
        velocity=e.velocity,
        end_velocity=e.velocity,
        articulation="legato" if legato else "normal",
        detune_offset_cents=0,
        vibrato_hz=actor.vibrato_hz,
        vibrato_cents=(actor.vibrato_cents or 0) * min(1.0, hold / 0.35),
        vibrato_delay_s=actor.vibrato_delay_s,
        attack_scale=max(0.25, actor.attack_scale * min(1.0, hold / 0.25)),
        release_scale=actor.release_scale,
        messa_db=min(1.1, max(0.0, hold - 0.45)),
        gain_scale=10 ** (actor.gain_db / 20),
        transition=replace(before, next_kind=after.kind, next_overlap_s=after.overlap_s),
        support_start_s=max(0, e.start_s - 0.05),
        support_end_s=e.end_s + TAIL_S,
    )


def _sing(line, lane, engine, settings, seconds):
    tones = []
    for i, e in enumerate(line):
        joined = bool(i and line[i - 1].end_tick == e.start_tick and line[i - 1].pitch != e.pitch)
        tones.append(Tone(e.start_s, e.end_s, e.pitch, "o", e.velocity, legato=joined))
    chair = line[0].chair
    role = "A" if chair.section == 12 else "T"
    gesture = settings.ensemble.gesture
    player = Player(
        tract_shift=-0.22,
        tilt_db_octave=-0.2,
        vibrato_depth=gesture.vibrato_depth,
        vibrato_rate=gesture.vibrato_rate,
    )
    seed = SEED + 128 * (chair.desk - 1) + lane + 1_000_000 * (role == "T")
    mono = engine.solo(Line(role, tones), seconds=seconds, seed=seed, player=player)
    return 1.9 * mono, VoiceResolution("library", "cantabile/" + role, None)


def _row(e, lane, players, voice):
    return {
        **asdict(e),
        "part": e.chair.part.name,
        "desk": e.chair.code,
        "lane": lane,
        "players": players,
        "duration_s": e.end_s - e.start_s,
        "start_sample": round(e.start_s * RATE),
        "gate_end_sample": round(e.end_s * RATE),
        **asdict(voice),
    }


def _check_sound(y, e):
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError(f"Empty or invalid sound for event {e.index} on {e.chair.code}")


def render(performance: Performance, *, profile="neutral", backend="library"):
    """Return a normalized stereo float32 array at RATE and a per-attack audit."""
    chairs = defaultdict(list)
    for e in performance.events:
        if e.end_s - e.start_s > 90 or round(e.end_s * RATE) <= round(e.start_s * RATE):
            raise ValueError(f"Event {e.index} must occupy at least one sample and at most 90 s")
        chairs[e.chair].append(e)
    groups = {group(ch.section) for ch in chairs}
    settings, instruments, singer, pins = _models(profile, backend, groups)
    cfg = PerformanceConfig(
        mode="performance",
        sample_rate=RATE,
        a4_hz=settings.a4_hz,
        preset="chamber_orchestra",
        seed=SEED,
        max_workers=1,
        toggles=RenderToggles(humanize_timing=False, phrase_timing=False),
    )
    seconds = performance.seconds + TAIL_S
    n = round(seconds * RATE)
    buses = np.zeros((len(GROUPS), n, 2), np.float32)
    curves = defaultdict(dict)
    for point in performance.faders:
        curves[point.port, point.channel][round(point.time_s * RATE)] = point.gain
    audit = []
    for chair, events in chairs.items():
        gain = _fader(curves[events[0].port, events[0].channel], n)
        if gain is not None:
            for e in events:
                if not np.any(gain[round(e.start_s * RATE) : round(e.end_s * RATE)]):
                    raise ValueError(f"Muted gate on event {e.index} due to CC7/11")
        bus = buses[group(chair.section)]
        actors = build_chair_players(chair, cfg)
        for lane, line in enumerate(_lanes(events)):
            if singer is not None and group(chair.section) == 4:
                y, voice = _sing(line, lane, singer, settings, seconds)
                if gain is not None:
                    y *= gain
                for e in line:
                    _check_sound(y[round(e.start_s * RATE) : round(e.end_s * RATE)], e)
                    audit.append(_row(e, lane, 1, voice))
                place(bus, y, 0, -0.055)
                continue
            before = TransitionSpec("phrase_start")
            for i, e in enumerate(line):
                after = _join(e, line[i + 1] if i + 1 < len(line) else None)
                voices = set()
                for actor in actors:
                    cue = _schedule(e, lane, actor, before, after)
                    if backend == "library":
                        at, y, voice = instruments.event(cue, actor, cfg)
                    else:
                        at, y, voice = render_event_audio(cue, actor, instruments, cfg)
                    if at < 0 or at + len(y) + 8 > n:
                        raise ValueError(f"Dry sound exceeded output for event {e.index}")
                    if gain is not None:
                        y *= gain[at : at + len(y)]
                    _check_sound(y, e)
                    place(bus, y, at, actor.stage_x)
                    voices.add(voice)
                if len(voices) != 1:
                    raise ValueError(f"Different synthesis engines within {chair.code}")
                audit.append(_row(e, lane, len(actors), voices.pop()))
                before = after
    audit.sort(key=lambda row: row["index"])
    if [r["index"] for r in audit] != list(range(len(performance.events))):
        raise ValueError("An input attack was duplicated or lost")
    _verify(pins)
    y = perform(buses, settings)
    peak = float(np.max(np.abs(y)))
    if not np.isfinite(peak) or peak <= 1e-10:
        raise ValueError("Invalid or silent ensemble")
    # Match the Visiting listening room's RMS target when peak headroom permits.
    rms = float(np.sqrt(np.mean(np.square(y), dtype=np.float64)))
    scale = min(0.074 / rms, 0.88 / peak)
    y *= scale
    return y, {
        "sample_rate": RATE,
        "samples": n,
        "tail_s": TAIL_S,
        "gain": scale,
        "rms": rms * scale,
        "profile": profile,
        "a4_hz": settings.a4_hz,
        "assets": pins,
        "backend": backend,
        "seed": SEED,
        "preset": cfg.preset,
        "notes": len(audit),
        "voices": dict(Counter(r["voice_name"] for r in audit)),
        "fallbacks": dict(Counter(r["reason"] for r in audit if r["backend"] == "fallback")),
        "events": audit,
    }
