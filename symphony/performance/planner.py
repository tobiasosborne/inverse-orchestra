"""Score-to-performance planner with strict separation of performance and readback modes."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from symphony.score import PPQ, Chair, Score

from .config import DeskSpec, PerformanceConfig, PlayerSpec, canonical_json
from .roster import (
    BRASS_NAMES,
    ORGAN_NAMES,
    PERCUSSION_NAMES,
    PLUCKED_NAMES,
    STRING_NAMES,
    WIND_NAMES,
)


@dataclass(frozen=True)
class TransitionSpec:
    """Physical boundary behavior entering or leaving a note."""

    kind: str  # "phrase_start" | "legato_slur" | "bow_change" | "rearticulate" | "detached" | "pizzicato"
    overlap_s: float = 0.0
    dip_db: float = 0.0
    scoop_cents: float = 0.0
    bite_level: float = 0.0
    breath_before_s: float = 0.0
    prev_pitch: int | None = None
    next_kind: str = "phrase_end"
    next_overlap_s: float = 0.0
    next_gap_s: float = 1.0

    def to_cache_tuple(self) -> tuple[Any, ...]:
        return (
            self.kind,
            round(self.overlap_s, 6),
            round(self.dip_db, 4),
            round(self.scoop_cents, 4),
            round(self.bite_level, 4),
            round(self.breath_before_s, 6),
            self.prev_pitch,
            self.next_kind,
            round(self.next_overlap_s, 6),
            round(self.next_gap_s, 6),
        )


@dataclass(frozen=True)
class ScheduledEvent:
    """One fully planned note for a single physical player."""

    event_key: str
    player_id: str
    chair_code: str
    written_start: int
    written_stop: int
    voice: int
    lane: int
    pitch: int
    onset_s: float
    duration_s: float
    velocity: int
    end_velocity: int
    articulation: str
    detune_offset_cents: float
    vibrato_hz: float | None
    vibrato_cents: float | None
    vibrato_delay_s: float
    attack_scale: float
    release_scale: float
    messa_db: float
    gain_scale: float
    transition: TransitionSpec
    support_start_s: float
    support_end_s: float

    def to_cache_tuple(self) -> tuple[Any, ...]:
        return (
            self.event_key,
            self.written_start,
            self.written_stop,
            self.voice,
            self.lane,
            self.pitch,
            round(self.onset_s, 6),
            round(self.duration_s, 6),
            self.velocity,
            self.end_velocity,
            self.articulation,
            round(self.detune_offset_cents, 4),
            None if self.vibrato_hz is None else round(self.vibrato_hz, 4),
            None if self.vibrato_cents is None else round(self.vibrato_cents, 4),
            round(self.vibrato_delay_s, 4),
            round(self.attack_scale, 4),
            round(self.release_scale, 4),
            round(self.messa_db, 4),
            round(self.gain_scale, 6),
            self.transition.to_cache_tuple(),
        )


@dataclass(frozen=True)
class _RawChairNote:
    """Internal note extracted strictly according to the active render mode."""

    chair_code: str
    written_start: int
    written_stop: int
    voice: int
    detached: bool
    pitch: int
    velocity: int
    base_start_s: float
    base_end_s: float
    bar_index: int
    bar_offset: int
    bar_length: int
    meter_num: int
    meter_den: int


@dataclass(frozen=True)
class SharedConductorMap:
    """Shared orchestra-wide clock & dynamic curve depending ONLY on bars, clock & conductor."""

    ticks: np.ndarray
    times_s: np.ndarray
    dynamic_db: np.ndarray

    def time_at(self, tick: float) -> float:
        return float(np.interp(tick, self.ticks, self.times_s))

    def dynamic_at(self, tick: float) -> float:
        return float(np.interp(tick, self.ticks, self.dynamic_db))


def _event_rng(
    player_id: str, written_start: int, written_stop: int, pitch: int, voice: int, seed: int
) -> np.random.Generator:
    """Note-local deterministic RNG unaffected by insertions/deletions elsewhere in the score."""
    tag = canonical_json([player_id, written_start, written_stop, pitch, voice, seed, "plan"])
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def build_conductor_map(score: Score, config: PerformanceConfig) -> SharedConductorMap:
    """Build shared orchestral phrase timing purely from score.bars, score.clock and config.conductor.

    Strictly independent of individual notes so editing one chair never alters any other chair.
    """
    end_tick = score.bars[-1].stop
    step = max(1, PPQ // 4)  # 16th-note resolution (6 ticks at PPQ=24)
    grid = np.arange(0, end_tick + 1, step, dtype=np.int64)
    if grid[-1] != end_tick:
        grid = np.append(grid, end_tick)

    base_times = np.asarray(score.time(grid), dtype=np.float64)
    dyn_db = np.zeros_like(base_times)

    toggles = config.toggles
    rubato_active = (
        config.mode == "readback" and toggles.phrase_timing and toggles.rubato_scale > 0.0
    )

    if not rubato_active and config.conductor is None:
        return SharedConductorMap(grid.astype(np.float64), base_times, dyn_db)

    # Identify hypermetric phrase spans from bar structure (4-bar groups, splitting on meter change).
    phrases: list[tuple[int, int]] = []
    if score.bars:
        cur_start = score.bars[0].start
        bars_in_phrase = 0
        prev_meter = score.bars[0].meter
        for idx, bar in enumerate(score.bars):
            is_pickup = bar.short and idx == 0
            if is_pickup:
                phrases.append((bar.start, bar.stop))
                if idx + 1 < len(score.bars):
                    cur_start = score.bars[idx + 1].start
                    prev_meter = score.bars[idx + 1].meter
                bars_in_phrase = 0
                continue
            if bars_in_phrase > 0 and (bar.meter != prev_meter or bars_in_phrase >= 4):
                phrases.append((cur_start, bar.start))
                cur_start = bar.start
                bars_in_phrase = 0
            bars_in_phrase += 1
            prev_meter = bar.meter
        if bars_in_phrase > 0:
            phrases.append((cur_start, score.bars[-1].stop))

    mid_ticks = 0.5 * (grid[:-1] + grid[1:])
    dt_base = np.diff(base_times)
    stretch = np.ones_like(dt_base)

    if rubato_active:
        scale = float(toggles.rubato_scale)
        # Phrase-internal zero-mean rubato: breathes smoothly without cumulative drift vs score.clock.
        for p_idx, (p_start, p_stop) in enumerate(phrases):
            mask = (mid_ticks >= p_start) & (mid_ticks < p_stop)
            if not np.any(mask):
                continue
            u = (mid_ticks[mask] - p_start) / max(1.0, float(p_stop - p_start))
            # Slight opening breath, gentle forward momentum mid-phrase, graceful cadential ease.
            raw = (
                0.018 * np.exp(-u / 0.14)
                - 0.024 * np.sin(np.pi * u) ** 1.4
                + 0.032 * np.power(u, 3.2)
            )
            if p_idx == len(phrases) - 1 and (p_stop - p_start) >= PPQ * 2:
                # Subtle final cadence poise in the closing phrase.
                raw += 0.025 * np.power(u, 4.0)
            # Zero-mean over each phrase to prevent global barline drift over 10+ minute scores.
            weights = dt_base[mask]
            raw = raw - np.sum(raw * weights) / max(1e-9, np.sum(weights))
            stretch[mask] *= np.clip(1.0 + raw * scale, 0.88, 1.15)

        # Gentle downbeat agogic poise within each bar (zero-mean per bar).
        for bar in score.bars:
            if bar.short:
                continue
            mask = (mid_ticks >= bar.start) & (mid_ticks < bar.stop)
            if np.count_nonzero(mask) < 3:
                continue
            u_bar = (mid_ticks[mask] - bar.start) / float(bar.stop - bar.start)
            agogic = 0.011 * np.exp(-u_bar / 0.22) - 0.005 * np.sin(np.pi * u_bar)
            w = dt_base[mask]
            agogic = agogic - np.sum(agogic * w) / max(1e-9, np.sum(w))
            stretch[mask] *= np.clip(1.0 + agogic * scale, 0.94, 1.08)

    if config.conductor is not None and config.conductor.points:
        c_ticks = np.array([p.tick for p in config.conductor.points], dtype=np.float64)
        c_tempo = np.array([p.tempo_scale for p in config.conductor.points], dtype=np.float64)
        c_dyn = np.array([p.dynamic_db for p in config.conductor.points], dtype=np.float64)
        if config.mode == "readback":
            # tempo_scale > 1 means faster (shorter dt); < 1 means slower (longer dt).
            stretch *= 1.0 / np.interp(mid_ticks, c_ticks, c_tempo)
        if toggles.phrase_dynamics:
            dyn_db += np.interp(grid, c_ticks, c_dyn)

    times = np.empty_like(base_times)
    times[0] = base_times[0]
    times[1:] = base_times[0] + np.cumsum(dt_base * stretch)
    return SharedConductorMap(grid.astype(np.float64), times, dyn_db)


def _extract_chair_notes(
    score: Score,
    chair: Chair,
    conductor: SharedConductorMap,
    config: PerformanceConfig,
) -> list[_RawChairNote]:
    """Extract notes for a single chair with strict mode separation.

    - performance mode: reads ONLY attack.start and attack.end of selected score.notes.
      Unselected entries in score.attacks are completely ignored.
    - readback mode: NEVER accesses attack.start, attack.end, confidence, affinity or source.
      Uses EXCLUSIVELY written coordinates + score.clock / shared conductor map.
    """
    notes: list[_RawChairNote] = []
    mode = config.mode
    use_vel = True if mode == "performance" else config.toggles.use_score_velocities

    # Iterate strictly over score.rows() so unselected attacks are never inspected.
    for written, attack in score.rows():
        if attack.chair != chair:
            continue
        bar_idx, bar_off = score.locate(written.start)
        bar = score.bars[bar_idx]
        if mode == "performance":
            start_s = float(attack.start)
            end_s = float(attack.end)
        else:
            # Strict readback: never touch attack.start / attack.end / confidence / affinity / source!
            start_s = conductor.time_at(written.start)
            end_s = conductor.time_at(written.stop)
        vel = int(attack.velocity) if use_vel else 76
        notes.append(
            _RawChairNote(
                chair_code=chair.code,
                written_start=written.start,
                written_stop=written.stop,
                voice=written.voice,
                detached=written.detached,
                pitch=int(attack.pitch),
                velocity=vel,
                base_start_s=start_s,
                base_end_s=max(start_s + 0.025, end_s),
                bar_index=bar_idx,
                bar_offset=bar_off,
                bar_length=bar.stop - bar.start,
                meter_num=bar.numerator,
                meter_den=bar.denominator,
            )
        )
    notes.sort(key=lambda n: (n.written_start, n.voice, -n.pitch, n.written_stop))
    return notes


def _assign_notes_to_player(
    raw_notes: list[_RawChairNote],
    player: PlayerSpec,
) -> list[tuple[_RawChairNote, int, int]]:
    """Assign a chair's notes to a specific player, supporting orchestral divisi and double stops.

    Returns list of (note, lane_index, divisi_count).
    - For sections (section_size >= 2): simultaneous written chords / multi-voice divisi are split
      deterministically across outside/inside players (e.g. even players upper, odd players lower).
    - For soloists / single-player desks (section_size == 1): simultaneous notes occupy distinct
      polyphonic lanes so double stops / harp arpeggios / organ chords all sound cleanly.
    """
    if not raw_notes:
        return []

    # Group notes that overlap in written tick space into local simultaneous clusters.
    assigned: list[tuple[_RawChairNote, int, int]] = []
    if player.section_size >= 2:
        # Sweep in written_start order (O(N * active_polyphony)) for 10+ min score scalability.
        active: list[_RawChairNote] = []
        idx = 0
        total = len(raw_notes)
        while idx < total:
            t_start = raw_notes[idx].written_start
            batch: list[_RawChairNote] = []
            while idx < total and raw_notes[idx].written_start == t_start:
                batch.append(raw_notes[idx])
                idx += 1
            active = [o for o in active if o.written_stop > t_start]
            active.extend(batch)
            active.sort(key=lambda x: (-x.pitch, x.voice, x.written_start))
            k = len(active)
            for n in batch:
                if k <= 1:
                    assigned.append((n, 0, 1))
                else:
                    rank = next(
                        i
                        for i, x in enumerate(active)
                        if x.pitch == n.pitch
                        and x.voice == n.voice
                        and x.written_start == n.written_start
                    )
                    if k <= player.section_size:
                        if player.member_index % k == rank:
                            assigned.append((n, 0, k))
                    else:
                        if rank % player.section_size == player.member_index:
                            assigned.append((n, rank // player.section_size, player.section_size))
        return _resolve_lane_overlaps(assigned)

    # Single-player desk: greedy non-overlapping lane packing (preserves double stops/chords).
    lane_ends: list[int] = []
    for n in raw_notes:
        placed = -1
        for li, end_tick in enumerate(lane_ends):
            if end_tick <= n.written_start:
                placed = li
                lane_ends[li] = n.written_stop
                break
        if placed < 0:
            placed = len(lane_ends)
            lane_ends.append(n.written_stop)
        assigned.append((n, placed, 1))
    return assigned


def _resolve_lane_overlaps(
    items: list[tuple[_RawChairNote, int, int]],
) -> list[tuple[_RawChairNote, int, int]]:
    """Keep each lane strictly monophonic so physical transitions are unambiguous."""
    items.sort(key=lambda x: (x[0].written_start, -x[0].pitch, x[0].voice))
    lane_ends: list[int] = []
    out: list[tuple[_RawChairNote, int, int]] = []
    for n, _lane, div_k in items:
        placed = -1
        for li, end_tick in enumerate(lane_ends):
            if end_tick <= n.written_start:
                placed = li
                lane_ends[li] = n.written_stop
                break
        if placed < 0:
            placed = len(lane_ends)
            lane_ends.append(n.written_stop)
        out.append((n, placed, div_k))
    return out


def _detect_phrases(lane_notes: list[_RawChairNote]) -> list[tuple[int, int]]:
    """Segment one monophonic lane into musical phrases separated by rests."""
    if not lane_notes:
        return []
    phrases: list[tuple[int, int]] = []
    start_idx = 0
    for i in range(1, len(lane_notes)):
        gap_s = lane_notes[i].base_start_s - lane_notes[i - 1].base_end_s
        if gap_s >= 0.22:
            phrases.append((start_idx, i))
            start_idx = i
    phrases.append((start_idx, len(lane_notes)))
    return phrases


def _phrase_dynamics_curve(
    lane_notes: list[_RawChairNote],
    phrases: list[tuple[int, int]],
    conductor: SharedConductorMap,
    enabled: bool,
) -> list[tuple[float, float, float]]:
    """Return per-note (vel_delta, end_vel_delta, messa_db) for expressive phrasing."""
    out: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(lane_notes)
    if not enabled:
        return out
    for lo, hi in phrases:
        span = lane_notes[lo:hi]
        m = len(span)
        if m == 0:
            continue
        # Score phrase apex by melodic height and duration prominence.
        pitches = np.array([n.pitch for n in span], dtype=np.float64)
        durs = np.array([n.base_end_s - n.base_start_s for n in span], dtype=np.float64)
        p_norm = (pitches - pitches.min()) / max(1.0, pitches.max() - pitches.min())
        d_norm = durs / max(0.05, durs.max())
        pos = np.linspace(0.0, 1.0, m) if m > 1 else np.array([0.5])
        arch_prior = np.sin(np.pi * np.clip(0.15 + 0.7 * pos, 0.0, 1.0))
        apex_idx = int(np.argmax(0.55 * p_norm + 0.25 * d_norm + 0.20 * arch_prior))
        apex_u = pos[apex_idx]

        for j, n in enumerate(span):
            u = pos[j]
            # Smooth crescendo toward apex, graceful release toward cadence.
            if m == 1:
                phrase_vel = 0.0
            elif u <= apex_u:
                frac = u / max(0.05, apex_u)
                phrase_vel = -4.5 + 9.5 * (frac**0.85)
            else:
                frac = (u - apex_u) / max(0.05, 1.0 - apex_u)
                phrase_vel = 5.0 - 10.5 * (frac**1.2)
            # Subtle metric downbeat warmth.
            metric_vel = 2.4 if n.bar_offset == 0 else (-1.0 if n.bar_offset % PPQ != 0 else 0.0)
            # Shared conductor dynamic curve (dB -> approximate MIDI velocity units).
            cond_vel = conductor.dynamic_at(n.written_start) * 3.0
            start_delta = phrase_vel + metric_vel + cond_vel

            # End-velocity smoothly leans toward next note or tapers at phrase ending.
            dur = n.base_end_s - n.base_start_s
            if j + 1 < m:
                next_pitch = span[j + 1].pitch
                lean = np.clip((next_pitch - n.pitch) * 0.65, -4.5, 5.5)
                end_delta = start_delta + lean
            else:
                end_delta = start_delta - (6.0 if dur >= 0.45 else 3.0)

            # Organic intra-note messa di voce swell for sustained notes (>= 0.55 s).
            messa_db = float(np.clip((dur - 0.45) * 1.4, 0.0, 1.85)) if dur >= 0.55 else 0.0
            out[lo + j] = (float(start_delta), float(end_delta), messa_db)
    return out


def plan_player_events(
    score: Score,
    chair: Chair,
    player: PlayerSpec,
    conductor: SharedConductorMap,
    config: PerformanceConfig,
) -> tuple[ScheduledEvent, ...]:
    """Plan all sounding ScheduledEvents for one physical musician."""
    desk_spec = config.desks.get(chair.code, DeskSpec())
    raw_notes = _extract_chair_notes(score, chair, conductor, config)
    assigned = _assign_notes_to_player(raw_notes, player)
    if not assigned:
        return ()

    toggles = config.toggles
    family = player.family
    is_string = family in STRING_NAMES
    is_wind_or_brass = family in WIND_NAMES or family in BRASS_NAMES
    is_perc_or_plucked = family in PLUCKED_NAMES or family in PERCUSSION_NAMES
    is_organ = family in ORGAN_NAMES
    force_pizz = desk_spec.articulation == "pizzicato"

    # Group assigned notes by monophonic lane.
    lanes: dict[int, list[tuple[_RawChairNote, int]]] = {}
    for note, lane, div_k in assigned:
        lanes.setdefault(lane, []).append((note, div_k))

    scheduled: list[ScheduledEvent] = []
    for lane, items in sorted(lanes.items()):
        items.sort(key=lambda x: x[0].written_start)
        lane_notes = [n for n, _ in items]
        phrases = _detect_phrases(lane_notes)
        dyn_curve = _phrase_dynamics_curve(
            lane_notes, phrases, conductor, enabled=toggles.phrase_dynamics
        )

        # First pass: determine realized onset/duration for each note in this lane.
        realized: list[dict[str, Any]] = []
        phrase_starts = {lo for lo, _ in phrases}
        breath_load = 0.0

        for i, (note, div_k) in enumerate(items):
            rng = _event_rng(
                player.player_id,
                note.written_start,
                note.written_stop,
                note.pitch,
                note.voice,
                config.seed,
            )
            prev = lane_notes[i - 1] if i > 0 else None
            gap_from_prev = (note.base_start_s - prev.base_end_s) if prev is not None else 99.0
            is_phrase_start = i in phrase_starts
            base_dur = max(0.025, note.base_end_s - note.base_start_s)

            # Update simple wind/brass breath load across phrases.
            if is_wind_or_brass:
                breath_load *= float(np.exp(-max(0.0, gap_from_prev) / 0.30))

            # Classify incoming transition kind.
            if force_pizz:
                trans_kind = "pizzicato"
                artic = "pizzicato"
            elif is_perc_or_plucked or is_organ:
                trans_kind = "phrase_start" if is_phrase_start else "detached"
                artic = "short" if note.detached else "normal"
            elif note.detached:
                trans_kind = "phrase_start" if is_phrase_start else "detached"
                artic = "short"
            elif is_phrase_start or prev is None or gap_from_prev > 0.085:
                trans_kind = "phrase_start"
                artic = desk_spec.articulation if desk_spec.articulation != "normal" else "normal"
            elif prev.pitch == note.pitch:
                trans_kind = "bow_change" if is_string else "rearticulate"
                artic = "normal"
            else:
                interval = abs(note.pitch - prev.pitch)
                max_slur = 12 if is_string else 9
                if interval <= max_slur and gap_from_prev <= 0.065:
                    trans_kind = "legato_slur"
                    artic = "legato"
                else:
                    trans_kind = "bow_change" if is_string else "rearticulate"
                    artic = "normal"

            # Per-player onset dispersion around the shared desk cue.
            if toggles.humanize_timing and player.onset_jitter_s > 0.0:
                # Tighter timing on crisp detached/fast attacks, warmer spread on slow lyrical entries.
                tight = 0.62 if (artic == "short" or base_dur < 0.22) else 1.0
                if is_phrase_start and player.role == "principal":
                    tight *= 0.7
                jitter = float(rng.normal(0.0, player.onset_jitter_s * tight))
                delta_t = float(
                    np.clip(
                        player.onset_bias_s * tight + jitter,
                        -min(0.025, base_dur * 0.22),
                        min(0.025, base_dur * 0.22),
                    )
                )
            else:
                delta_t = 0.0

            onset_s = max(0.0, note.base_start_s + delta_t)

            # Subtle per-note landing intonation variation (bounded so ensemble stays in tune).
            if toggles.humanize_tuning and player.intonation_drift_cents > 0.0:
                note_cents = float(
                    np.clip(rng.normal(0.0, player.intonation_drift_cents), -6.5, 6.5)
                )
            else:
                note_cents = 0.0

            # Velocity & dynamic shading.
            v_delta, ev_delta, messa_db = dyn_curve[i]
            if toggles.humanize_timbre:
                player_v_jitter = float(rng.normal(0.0, 2.2))
            else:
                player_v_jitter = 0.0
            vel = int(np.clip(round(note.velocity + v_delta + player_v_jitter), 16, 125))
            end_vel = int(np.clip(round(note.velocity + ev_delta + player_v_jitter), 14, 125))

            # Context-aware vibrato: blooming on lyrical sustained notes, restrained on rapid/detached.
            vib_hz = player.vibrato_hz
            vib_cents = player.vibrato_cents
            vib_delay = player.vibrato_delay_s
            if vib_cents is not None and vib_cents > 0.0:
                if artic in ("short", "pizzicato") or base_dur < 0.20:
                    vib_cents = vib_cents * 0.18
                elif base_dur < 0.40:
                    vib_cents = vib_cents * (0.35 + 0.65 * (base_dur - 0.20) / 0.20)
                else:
                    # Subtle vibrato richness with dynamic warmth and phrase prominence.
                    dyn_boost = 1.0 + 0.18 * ((vel - 75.0) / 45.0)
                    vib_cents = float(np.clip(vib_cents * dyn_boost, 0.0, 38.0))
                if toggles.humanize_vibrato and vib_hz is not None:
                    vib_hz = float(np.clip(vib_hz + rng.normal(0.0, 0.14), 3.0, 7.5))
                    vib_delay = float(
                        np.clip(
                            vib_delay + rng.uniform(-0.025, 0.03), 0.015, min(0.28, base_dur * 0.45)
                        )
                    )

            # Context-aware attack/release scaling (fixes slow isolated-sample attacks on moving passages).
            atk_scale = player.attack_scale
            rel_scale = player.release_scale
            if artic == "short":
                atk_scale *= 0.45
                rel_scale *= 0.65
            elif trans_kind == "legato_slur":
                atk_scale *= 0.55
            elif trans_kind == "bow_change":
                atk_scale *= 0.50
            elif base_dur < 0.30:
                atk_scale *= max(0.35, base_dur / 0.30)
            atk_scale = float(np.clip(atk_scale, 0.25, 3.5))
            rel_scale = float(np.clip(rel_scale, 0.25, 3.5))

            # Breath intake duration before exposed wind/brass phrase entries.
            breath_s = 0.0
            if (
                is_wind_or_brass
                and toggles.gestures
                and toggles.gesture_scale > 0.0
                and is_phrase_start
                and gap_from_prev >= 0.32
                and onset_s >= 0.16
            ):
                breath_s = float(
                    np.clip(0.14 + 0.08 * breath_load + rng.uniform(-0.02, 0.03), 0.11, 0.24)
                )

            if is_wind_or_brass:
                breath_load = min(1.0, breath_load + base_dur * (vel / 76.0) ** 1.3 / 6.5)

            realized.append(
                {
                    "note": note,
                    "div_k": div_k,
                    "onset_s": onset_s,
                    "base_dur": base_dur,
                    "trans_kind": trans_kind,
                    "artic": artic,
                    "vel": vel,
                    "end_vel": end_vel,
                    "messa_db": 0.0
                    if (is_perc_or_plucked or is_organ or artic in ("short", "pizzicato"))
                    else messa_db,
                    "note_cents": note_cents,
                    "vib_hz": vib_hz,
                    "vib_cents": vib_cents,
                    "vib_delay": vib_delay,
                    "atk_scale": atk_scale,
                    "rel_scale": rel_scale,
                    "breath_s": breath_s,
                    "rng": rng,
                }
            )

        # Second pass: resolve neighbor overlaps, physical transition specs, and support windows.
        trans_scale = toggles.transition_scale if toggles.physical_transitions else 0.0
        for i, item in enumerate(realized):
            note: _RawChairNote = item["note"]
            prev_item = realized[i - 1] if i > 0 else None
            next_item = realized[i + 1] if i + 1 < len(realized) else None
            rng: np.random.Generator = item["rng"]

            onset_s = item["onset_s"]
            # Prevent onset inversion with previous note in same lane.
            if prev_item is not None and onset_s <= prev_item["onset_s"] + 0.02:
                onset_s = prev_item["onset_s"] + 0.02
                item["onset_s"] = onset_s

            # Determine active sounding duration.
            if next_item is not None:
                avail = max(0.025, next_item["onset_s"] - onset_s)
            else:
                avail = item["base_dur"]

            next_kind = next_item["trans_kind"] if next_item is not None else "phrase_end"
            raw_dur = min(item["base_dur"], avail) if next_item is not None else item["base_dur"]
            if item["artic"] == "short":
                # Mode 1 honors attack.end; Mode 2 uses compact detached hold.
                dur_s = raw_dur if config.mode == "performance" else max(0.035, raw_dur * 0.68)
            elif next_kind == "legato_slur" and trans_scale > 0.0:
                # Sustain smoothly right across the boundary into the physical slur join.
                dur_s = max(0.03, avail)
            elif next_kind in ("bow_change", "rearticulate") and trans_scale > 0.0:
                # Brief micro-turn clearance without dead silence.
                dur_s = max(0.03, avail - min(0.012, avail * 0.12))
            else:
                dur_s = max(0.025, raw_dur)

            # Build incoming physical TransitionSpec.
            kind = item["trans_kind"]
            overlap_s = 0.0
            dip_db = 0.0
            scoop_cents = 0.0
            bite_level = 0.0
            prev_pitch = prev_item["note"].pitch if prev_item is not None else None

            if trans_scale > 0.0 and prev_item is not None:
                delta_p = note.pitch - prev_item["note"].pitch
                if kind == "legato_slur":
                    # Smooth connected finger/breath handoff with subtle interval-dependent scoop.
                    base_w = 0.032 + 0.004 * min(abs(delta_p), 12)
                    overlap_s = float(
                        np.clip(
                            base_w * rng.uniform(0.85, 1.15) * trans_scale,
                            0.016,
                            min(0.078, dur_s * 0.42),
                        )
                    )
                    # Realistic 1.6-4.2 dB finger-change / string-crossing dip.
                    dip_db = float(
                        np.clip(
                            (1.8 + 0.22 * min(abs(delta_p), 10))
                            * rng.uniform(0.8, 1.2)
                            * trans_scale,
                            0.5,
                            5.5,
                        )
                    )
                    if is_string:
                        # Subtle expressive pitch scoop / finger glide (stronger on lyrical leaps).
                        lyrical = 1.0 if (dur_s >= 0.35 and abs(delta_p) >= 2) else 0.42
                        scoop_mag = (
                            -np.sign(delta_p)
                            * min(abs(delta_p) * 14.0, 68.0)
                            * player.portamento_propensity
                            * lyrical
                            * rng.uniform(0.65, 1.35)
                            * trans_scale
                        )
                        scoop_cents = float(np.clip(scoop_mag, -75.0, 75.0))
                        # Subtle rosin/string-crossing sheen on wider shifts.
                        bite_level = float(
                            (0.25 if abs(delta_p) >= 5 else 0.12) * rng.uniform(0.7, 1.3)
                        )
                    else:
                        scoop_cents = float(
                            np.clip(
                                -np.sign(delta_p) * min(abs(delta_p) * 6.0, 24.0) * trans_scale,
                                -28.0,
                                28.0,
                            )
                        )
                        bite_level = 0.10
                elif kind in ("bow_change", "rearticulate"):
                    overlap_s = float(
                        np.clip(
                            0.026 * rng.uniform(0.85, 1.15) * trans_scale,
                            0.014,
                            min(0.045, dur_s * 0.35),
                        )
                    )
                    dip_db = float(np.clip(5.2 * rng.uniform(0.82, 1.18) * trans_scale, 1.5, 8.5))
                    scoop_cents = float(rng.normal(0.0, 3.5) * trans_scale) if is_string else 0.0
                    bite_level = float((0.55 if is_string else 0.38) * rng.uniform(0.8, 1.2))
            elif kind == "phrase_start":
                bite_level = 0.28 if is_string else (0.22 if is_wind_or_brass else 0.0)
            elif kind == "detached":
                bite_level = 0.45 if is_string else (0.35 if is_wind_or_brass else 0.0)

            # Outgoing join metadata so the synthesizer shapes release smoothly.
            if next_item is not None:
                next_gap_s = max(0.0, next_item["onset_s"] - (onset_s + dur_s))
                next_overlap_s = (
                    float(min(0.055, dur_s * 0.35) * trans_scale)
                    if next_kind == "legato_slur"
                    else (
                        float(min(0.028, dur_s * 0.25) * trans_scale)
                        if next_kind in ("bow_change", "rearticulate")
                        else 0.0
                    )
                )
            else:
                next_gap_s = 1.0
                next_overlap_s = 0.0

            transition = TransitionSpec(
                kind=kind,
                overlap_s=overlap_s,
                dip_db=dip_db,
                scoop_cents=scoop_cents,
                bite_level=bite_level,
                breath_before_s=item["breath_s"],
                prev_pitch=prev_pitch,
                next_kind=next_kind,
                next_overlap_s=next_overlap_s,
                next_gap_s=next_gap_s,
            )

            # Divisi gain compensation (when section splits 2 ways, each player holds slightly warmer presence).
            div_gain = float(np.sqrt(item["div_k"])) ** 0.25 if item["div_k"] > 1 else 1.0
            gain_scale = float(10.0 ** (player.gain_db / 20.0)) * div_gain

            # Conservative acoustic support window (for exact block intersection).
            pre_pad = max(0.03, item["breath_s"] + 0.04, overlap_s + 0.02)
            tail_pad = max(
                0.45,
                1.35 * item["rel_scale"] + (0.85 if is_perc_or_plucked or force_pizz else 0.25),
            )
            support_start = max(0.0, onset_s - pre_pad)
            support_end = onset_s + dur_s + tail_pad

            ev_key = f"{player.player_id}@{note.written_start}:{note.written_stop}:v{note.voice}:p{note.pitch}"
            scheduled.append(
                ScheduledEvent(
                    event_key=ev_key,
                    player_id=player.player_id,
                    chair_code=chair.code,
                    written_start=note.written_start,
                    written_stop=note.written_stop,
                    voice=note.voice,
                    lane=lane,
                    pitch=note.pitch,
                    onset_s=onset_s,
                    duration_s=dur_s,
                    velocity=item["vel"],
                    end_velocity=item["end_vel"],
                    articulation=item["artic"],
                    detune_offset_cents=item["note_cents"],
                    vibrato_hz=item["vib_hz"],
                    vibrato_cents=item["vib_cents"],
                    vibrato_delay_s=item["vib_delay"],
                    attack_scale=item["atk_scale"],
                    release_scale=item["rel_scale"],
                    messa_db=item["messa_db"],
                    gain_scale=gain_scale,
                    transition=transition,
                    support_start_s=support_start,
                    support_end_s=support_end,
                )
            )

    scheduled.sort(key=lambda e: (e.onset_s, e.pitch, e.lane, e.event_key))
    return tuple(scheduled)
