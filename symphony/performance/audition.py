"""Original contrasting orchestral audition piece and 10+ minute scalability benchmark fixture."""

from __future__ import annotations

import numpy as np

from symphony.score import PPQ, Attack, Bar, Chair, Score, Written

# Orchestral chairs used in the original audition miniature (14 chairs -> 32 players in orchestra preset).
FLUTE_1 = Chair(0, 1)
OBOE_1 = Chair(1, 1)
CLARINET_1 = Chair(2, 1)
BASSOON_1 = Chair(3, 1)
HORN_1 = Chair(4, 1)
HORN_2 = Chair(4, 2)
TRUMPET_1 = Chair(5, 1)
TIMPANI_1 = Chair(7, 1)  # Honest deterministic fallback
VIOLIN_1 = Chair(8, 1)  # Independent Violin desk I (6 players)
VIOLIN_2 = Chair(8, 2)  # Independent Violin desk II (6 players)
VIOLA_1 = Chair(9, 1)  # 4 players
CELLO_1 = Chair(10, 1)  # 4 players
BASS_1 = Chair(11, 1)  # 3 players
HARP_1 = Chair(14, 1)  # Honest deterministic fallback


class _ScoreBuilder:
    """Helper for constructing valid, auditable symphony.score.Score fixtures."""

    def __init__(self) -> None:
        self.bars: list[Bar] = []
        self.clock: list[tuple[int, float]] = [(0, 0.25)]
        self._raw_events: list[tuple[Chair, int, int, int, int, int, bool]] = []
        self._tick = 0
        self._time = 0.25

    def add_bars(
        self,
        count: int,
        numerator: int,
        denominator: int,
        bpm_quarter: float,
        *,
        fifths: int = 0,
        mode: str = "major",
        end_bpm_quarter: float | None = None,
    ) -> int:
        """Append bars with optional smooth tempo transition; return opening tick."""
        start_tick = self._tick
        bar_ticks = PPQ * 4 * numerator // denominator
        for i in range(count):
            frac = i / max(1, count - 1) if count > 1 else 0.0
            bpm = (
                bpm_quarter
                if end_bpm_quarter is None
                else bpm_quarter + frac * (end_bpm_quarter - bpm_quarter)
            )
            bar_start = self._tick
            bar_stop = bar_start + bar_ticks
            self.bars.append(Bar(bar_start, bar_stop, numerator, denominator, fifths, mode))
            self._time += (bar_ticks / PPQ) * (60.0 / bpm)
            self._tick = bar_stop
            self.clock.append((bar_stop, round(self._time, 6)))
        return start_tick

    def note(
        self,
        chair: Chair,
        start: int,
        duration: int,
        pitch: int,
        velocity: int = 76,
        *,
        voice: int = 1,
        detached: bool = False,
    ) -> None:
        if duration <= 0:
            raise ValueError("Note duration must be positive")
        self._raw_events.append((chair, start, start + duration, pitch, velocity, voice, detached))

    def phrase(
        self,
        chair: Chair,
        start: int,
        steps: list[tuple[int | None, int, int, bool]],
        *,
        voice: int = 1,
    ) -> int:
        """Add a sequence of (pitch_or_None_for_rest, duration_ticks, velocity, detached)."""
        cur = start
        for pitch, dur, vel, det in steps:
            if pitch is not None:
                self.note(chair, cur, dur, pitch, vel, voice=voice, detached=det)
            cur += dur
        return cur

    def build(self, *, include_unselected_decoys: bool = False) -> Score:
        ticks_arr, times_arr = zip(*self.clock, strict=True)
        rng = np.random.default_rng(1904)
        attacks: list[Attack] = []
        notes: list[Written] = []
        # Deterministic canonical order.
        ordered = sorted(self._raw_events, key=lambda r: (r[1], r[0], r[5], -r[3]))
        for idx, (chair, t0, t1, pitch, vel, voice, det) in enumerate(ordered):
            nom_start = float(np.interp(t0, ticks_arr, times_arr))
            nom_end = float(np.interp(t1, ticks_arr, times_arr))
            # Synthetic performance timing distinct from exact written grid (tests Mode 1 vs Mode 2).
            shift = float(rng.uniform(-0.022, 0.028))
            a_start = max(0.05, nom_start + shift)
            dur = max(0.04, nom_end - nom_start)
            rel_factor = 0.58 if det else float(rng.uniform(0.90, 1.03))
            a_end = max(a_start + 0.035, a_start + dur * rel_factor)
            attacks.append(
                Attack(
                    start=round(a_start, 5),
                    end=round(a_end, 5),
                    pitch=int(pitch),
                    chair=chair,
                    velocity=int(np.clip(vel, 1, 127)),
                    confidence=0.96,
                    affinity=0.92,
                    source=idx,
                )
            )
            notes.append(Written(attack=idx, start=t0, stop=t1, voice=voice, detached=det))

        if include_unselected_decoys:
            # Extra attacks NOT referenced by any Written note (must be ignored by both modes!).
            attacks.extend(
                [
                    Attack(0.50, 1.20, 81, VIOLIN_1, 118, 0.42, 0.35, 9990),
                    Attack(3.10, 4.00, 62, TRUMPET_1, 122, 0.31, 0.25, 9991),
                    Attack(12.00, 13.50, 45, TIMPANI_1, 120, 0.28, 0.20, 9992),
                ]
            )

        return Score(
            bars=tuple(self.bars),
            clock=tuple(self.clock),
            attacks=tuple(attacks),
            notes=tuple(notes),
        )


def make_audition_score(*, include_unselected_decoys: bool = False) -> Score:
    """Compose 'Arioso e Scherzino' (~44 s): original contrasting orchestral miniature.

    Three contrasting sections:
      - Bars 1-8  (3/4, D minor, Andante cantabile): lush singing strings, antiphonal Violin I/II
                  dialogue, warm horns, plaintive solo oboe, delicate fallback harp & timpani.
      - Bars 9-16 (2/4, F major, Vivace scherzando): crisp detached spiccato strings tossed left/right,
                  playful bassoon & clarinet, sparkling flute turns, rhythmic timpani.
      - Bars 17-24 (4/4, D major, Maestoso -> Tranquillo): radiant tutti doublings (Flute+Oboe+Violin I),
                  Violin II divisi chords, noble horns & trumpet, dissolving to hushed pp strings.
    """
    b = _ScoreBuilder()
    Q = PPQ  # 24: quarter
    E = PPQ // 2  # 12: eighth
    H = PPQ * 2  # 48: half
    DH = PPQ * 3  # 72: dotted half
    DQ = PPQ + E  # 36: dotted quarter
    W = PPQ * 4  # 96: whole

    # =========================================================================
    # SECTION I: Bars 1-8 — Andante cantabile (3/4, D minor, ~66 BPM, ~21.8 s)
    # =========================================================================
    s1 = b.add_bars(8, 3, 4, 67.0, fifths=-1, mode="minor", end_bpm_quarter=62.0)

    # Double bass: warm foundational pedal / cadential motion
    b.phrase(
        BASS_1,
        s1,
        [
            (38, DH, 58, False),  # Bar 1: D2
            (38, DH, 56, False),  # Bar 2: D2
            (38, DH, 62, False),  # Bar 3: D2
            (45, DH, 64, False),  # Bar 4: A2
            (46, DH, 66, False),  # Bar 5: Bb2
            (43, DH, 65, False),  # Bar 6: G2
            (45, H, 68, False),
            (45, Q, 62, False),  # Bar 7: A2
            (38, H, 60, False),
            (None, Q, 0, False),  # Bar 8: D2 cadence breath
        ],
    )

    # Cello: warm singing tenor melody opening bars 1-2, then rich harmonic bass-tenor support
    b.phrase(
        CELLO_1,
        s1,
        [
            (50, H, 68, False),
            (53, Q, 72, False),  # Bar 1: D3 - F3
            (57, DQ, 76, False),
            (55, E, 72, False),
            (53, Q, 68, False),  # Bar 2: A3 - G3 - F3
            (50, H, 66, False),
            (53, Q, 68, False),  # Bar 3: D3 - F3
            (52, H, 70, False),
            (57, Q, 72, False),  # Bar 4: E3 - A3
            (58, H, 74, False),
            (53, Q, 70, False),  # Bar 5: Bb3 - F3
            (55, H, 74, False),
            (53, Q, 70, False),  # Bar 6: G3 - F3
            (52, H, 75, False),
            (57, Q, 68, False),  # Bar 7: E3 - A3
            (50, H, 62, False),
            (None, Q, 0, False),  # Bar 8: D3
        ],
    )

    # Viola: velvety middle cushion
    b.phrase(
        VIOLA_1,
        s1,
        [
            (57, DH, 58, False),  # Bar 1: A3
            (60, H, 60, False),
            (58, Q, 58, False),  # Bar 2: C4 - Bb3
            (57, DH, 62, False),  # Bar 3: A3
            (57, H, 64, False),
            (61, Q, 66, False),  # Bar 4: A3 - C#4
            (62, H, 68, False),
            (62, Q, 66, False),  # Bar 5: D4
            (62, H, 70, False),
            (58, Q, 66, False),  # Bar 6: D4 - Bb3
            (57, H, 70, False),
            (61, Q, 64, False),  # Bar 7: A3 - C#4
            (57, H, 58, False),
            (None, Q, 0, False),  # Bar 8: A3
        ],
    )

    # Harp (honest fallback): luminous arpeggios in bars 1-2 & 7-8
    harp_bars12 = [
        (50, E, 56, False),
        (57, E, 58, False),
        (62, E, 60, False),
        (65, E, 62, False),
        (69, E, 60, False),
        (74, E, 58, False),
        (53, E, 56, False),
        (57, E, 58, False),
        (60, E, 60, False),
        (65, E, 62, False),
        (69, E, 60, False),
        (72, E, 56, False),
    ]
    b.phrase(HARP_1, s1, harp_bars12)
    b.phrase(
        HARP_1,
        s1 + 6 * DH,
        [
            (57, E, 60, False),
            (61, E, 62, False),
            (64, E, 64, False),
            (69, E, 64, False),
            (73, E, 60, False),
            (76, E, 56, False),
            (50, Q, 58, False),
            (62, Q, 54, False),
            (None, Q, 0, False),
        ],
    )

    # Violin I (front-left, 6 players): enters bar 3 with soaring cantabile theme
    b.phrase(
        VIOLIN_1,
        s1 + 2 * DH,
        [
            (69, Q, 72, False),
            (74, H, 80, False),  # Bar 3: A4 -> D5 (upward 4th)
            (77, DQ, 84, False),
            (76, E, 80, False),
            (74, Q, 76, False),  # Bar 4: F5 - E5 - D5
            (74, Q, 78, False),
            (77, Q, 84, False),
            (81, Q, 88, False),  # Bar 5: D5 -> F5 -> A5
            (79, DQ, 86, False),
            (77, E, 82, False),
            (76, Q, 78, False),  # Bar 6: G5 - F5 - E5
            (74, Q, 80, False),
            (73, H, 76, False),  # Bar 7: D5 - C#5
            (74, H, 68, False),
            (None, Q, 0, False),  # Bar 8: D5 tender release
        ],
    )

    # Violin II (front-right, 6 players): answers Violin I antiphonally from bar 4
    b.phrase(
        VIOLIN_2,
        s1 + 3 * DH,
        [
            (64, Q, 66, False),
            (69, H, 72, False),  # Bar 4: E4 -> A4 answer
            (70, DQ, 76, False),
            (69, E, 74, False),
            (65, Q, 72, False),  # Bar 5: Bb4 - A4 - F4
            (67, H, 76, False),
            (70, Q, 74, False),  # Bar 6: G4 -> Bb4
            (69, H, 74, False),
            (67, Q, 68, False),  # Bar 7: A4 - G4
            (65, H, 62, False),
            (None, Q, 0, False),  # Bar 8: F4
        ],
    )

    # Horns I & II: warm glowing sustained fifths/thirds bars 3-8
    b.phrase(
        HORN_1,
        s1 + 2 * DH,
        [
            (65, DH, 60, False),  # F4
            (64, DH, 62, False),  # E4
            (65, DH, 66, False),  # F4
            (67, DH, 68, False),  # G4
            (64, DH, 66, False),  # E4
            (62, H, 56, False),
            (None, Q, 0, False),  # D4
        ],
    )
    b.phrase(
        HORN_2,
        s1 + 2 * DH,
        [
            (57, DH, 56, False),  # A3
            (57, DH, 58, False),  # A3
            (58, DH, 62, False),  # Bb3
            (58, DH, 64, False),  # Bb3
            (57, DH, 62, False),  # A3
            (57, H, 54, False),
            (None, Q, 0, False),  # A3
        ],
    )

    # Oboe solo counter-melody bars 5-8
    b.phrase(
        OBOE_1,
        s1 + 4 * DH,
        [
            (None, Q, 0, False),
            (74, Q, 72, False),
            (77, Q, 76, False),  # Bar 5: D5 - F5
            (76, H, 78, False),
            (74, Q, 74, False),  # Bar 6: E5 - D5
            (73, DQ, 76, False),
            (74, E, 72, False),
            (76, Q, 70, False),  # Bar 7: C#5 - D5 - E5
            (74, H, 62, False),
            (None, Q, 0, False),  # Bar 8: D5
        ],
    )

    # Clarinet & Bassoon warm cadence support bars 6-8
    b.phrase(
        CLARINET_1,
        s1 + 5 * DH,
        [
            (67, H, 62, False),
            (70, Q, 64, False),
            (69, H, 66, False),
            (67, Q, 60, False),
            (65, H, 56, False),
            (None, Q, 0, False),
        ],
    )
    b.phrase(
        BASSOON_1,
        s1 + 5 * DH,
        [
            (55, DH, 62, False),
            (57, H, 66, False),
            (52, Q, 60, False),
            (50, H, 58, False),
            (None, Q, 0, False),
        ],
    )
    # Timpani soft cadence anchor bars 7-8
    b.phrase(
        TIMPANI_1,
        s1 + 6 * DH,
        [(45, Q, 58, True), (None, H, 0, False), (50, H, 62, True), (None, Q, 0, False)],
    )

    # =========================================================================
    # SECTION II: Bars 9-16 — Vivace scherzando (2/4, F major, ~124 BPM, ~7.8 s)
    # =========================================================================
    s2 = b.add_bars(8, 2, 4, 122.0, fifths=-1, mode="major", end_bpm_quarter=128.0)

    # Antiphonal detached spiccato between Violin I (left) and Violin II (right)!
    b.phrase(
        VIOLIN_1,
        s2,
        [
            # Bar 9: Vln I leads crisp F-major motif
            (77, E, 84, True),
            (81, E, 86, True),
            (79, E, 82, True),
            (77, E, 80, True),
            # Bar 10: Vln I rests while Vln II echoes!
            (None, H, 0, False),
            # Bar 11: Vln I playful leap
            (81, E, 88, True),
            (84, E, 90, True),
            (82, E, 86, True),
            (81, E, 84, True),
            # Bar 12: quick cadence
            (79, Q, 86, True),
            (None, Q, 0, False),
            # Bar 13: dialogue accelerates (alternating beats)
            (77, E, 86, True),
            (79, E, 88, True),
            (None, Q, 0, False),
            # Bar 14:
            (81, E, 90, True),
            (82, E, 92, True),
            (None, Q, 0, False),
            # Bar 15-16: surging repeated-note bow-change crescendo into D major!
            (81, E, 88, False),
            (81, E, 92, False),
            (81, E, 96, False),
            (81, E, 100, False),
            (81, E, 102, False),
            (83, E, 104, False),
            (85, Q, 108, False),
        ],
    )

    b.phrase(
        VIOLIN_2,
        s2,
        [
            # Bar 9: crisp off-beat punctuation
            (None, Q, 0, False),
            (69, E, 76, True),
            (65, E, 74, True),
            # Bar 10: Vln II echoes Vln I from the RIGHT side of stage!
            (72, E, 84, True),
            (77, E, 86, True),
            (76, E, 82, True),
            (72, E, 80, True),
            # Bar 11:
            (None, Q, 0, False),
            (74, E, 80, True),
            (72, E, 78, True),
            # Bar 12:
            (72, E, 82, True),
            (76, E, 84, True),
            (79, Q, 86, True),
            # Bar 13: answers Vln I on beat 2!
            (None, Q, 0, False),
            (74, E, 86, True),
            (76, E, 88, True),
            # Bar 14:
            (None, Q, 0, False),
            (77, E, 90, True),
            (79, E, 92, True),
            # Bar 15-16: energetic repeated bow-changes driving to dominant A
            (76, E, 88, False),
            (76, E, 92, False),
            (76, E, 96, False),
            (76, E, 100, False),
            (76, E, 102, False),
            (79, E, 104, False),
            (81, Q, 108, False),
        ],
    )

    # Viola, Cello & Double bass buoyant dance pulse
    b.phrase(
        VIOLA_1,
        s2,
        [
            (60, E, 74, True),
            (None, E, 0, False),
            (65, E, 72, True),
            (None, E, 0, False),
            (60, E, 74, True),
            (None, E, 0, False),
            (64, E, 72, True),
            (None, E, 0, False),
            (65, E, 78, True),
            (None, E, 0, False),
            (62, E, 76, True),
            (None, E, 0, False),
            (60, E, 80, True),
            (64, E, 80, True),
            (67, Q, 82, True),
            (65, E, 80, True),
            (None, E, 0, False),
            (62, E, 82, True),
            (None, E, 0, False),
            (65, E, 84, True),
            (None, E, 0, False),
            (67, E, 86, True),
            (None, E, 0, False),
            (69, Q, 90, False),
            (69, Q, 94, False),
            (69, Q, 98, False),
            (73, Q, 104, False),
        ],
    )
    b.phrase(
        CELLO_1,
        s2,
        [
            (53, Q, 78, True),
            (48, Q, 74, True),
            (53, Q, 78, True),
            (48, Q, 74, True),
            (53, Q, 80, True),
            (50, Q, 78, True),
            (48, E, 82, True),
            (52, E, 82, True),
            (55, Q, 84, True),
            (53, Q, 82, True),
            (50, Q, 82, True),
            (53, Q, 86, True),
            (55, Q, 88, True),
            (57, E, 90, False),
            (57, E, 92, False),
            (57, E, 96, False),
            (57, E, 98, False),
            (57, Q, 102, False),
            (52, Q, 104, False),
        ],
    )
    b.phrase(
        BASS_1,
        s2,
        [
            (41, Q, 76, True),
            (None, Q, 0, False),
            (41, Q, 76, True),
            (None, Q, 0, False),
            (41, Q, 80, True),
            (38, Q, 78, True),
            (36, Q, 82, True),
            (None, Q, 0, False),
            (41, Q, 82, True),
            (38, Q, 82, True),
            (41, Q, 86, True),
            (43, Q, 88, True),
            (45, Q, 94, False),
            (45, Q, 98, False),
            (45, H, 104, False),
        ],
    )

    # Playful Woodwind scherzando (Bassoon + Clarinet + Flute sparkle)
    b.phrase(
        BASSOON_1,
        s2,
        [
            (53, E, 80, True),
            (57, E, 82, True),
            (60, Q, 80, True),
            (55, E, 78, True),
            (58, E, 80, True),
            (60, Q, 78, True),
            (53, E, 82, True),
            (57, E, 84, True),
            (58, E, 82, True),
            (57, E, 80, True),
            (55, Q, 84, True),
            (48, Q, 80, True),
            (53, Q, 82, True),
            (50, Q, 82, True),
            (53, Q, 86, True),
            (55, Q, 88, True),
            (57, Q, 92, False),
            (52, Q, 96, False),
            (57, H, 102, False),
        ],
    )
    b.phrase(
        CLARINET_1,
        s2,
        [
            (None, Q, 0, False),
            (72, E, 78, True),
            (69, E, 76, True),
            (None, Q, 0, False),
            (70, E, 78, True),
            (67, E, 76, True),
            (69, E, 80, True),
            (72, E, 82, True),
            (74, Q, 82, True),
            (72, E, 84, True),
            (76, E, 86, True),
            (72, Q, 84, True),
            (69, Q, 82, True),
            (74, Q, 84, True),
            (72, Q, 88, True),
            (76, Q, 92, True),
            (76, Q, 94, False),
            (79, Q, 98, False),
            (81, H, 104, False),
        ],
    )
    b.phrase(
        FLUTE_1,
        s2 + 2 * H,  # Enters bar 11 with bright sparkling ornaments
        [
            (89, E, 80, True),
            (86, E, 82, True),
            (84, E, 80, True),
            (81, E, 78, True),
            (79, Q, 82, True),
            (84, Q, 84, True),
            (81, E, 84, True),
            (84, E, 86, True),
            (86, Q, 88, True),
            (84, E, 88, True),
            (86, E, 90, True),
            (88, Q, 92, True),
            (88, Q, 96, False),
            (88, Q, 100, False),
            (88, Q, 104, False),
            (91, Q, 108, False),
        ],
    )
    b.phrase(
        TIMPANI_1,
        s2,
        [
            (41, Q, 74, True),
            (None, Q, 0, False),
            (48, Q, 72, True),
            (None, Q, 0, False),
            (41, Q, 78, True),
            (None, Q, 0, False),
            (48, Q, 80, True),
            (48, Q, 82, True),
            (41, Q, 80, True),
            (None, Q, 0, False),
            (48, Q, 84, True),
            (None, Q, 0, False),
            (45, E, 88, True),
            (45, E, 92, True),
            (45, E, 96, True),
            (45, E, 100, True),
            (45, Q, 104, True),
            (45, Q, 108, True),
        ],
    )

    # =========================================================================
    # SECTION III: Bars 17-24 — Maestoso -> Tranquillo (4/4, D major, ~15 s)
    # =========================================================================
    s3 = b.add_bars(4, 4, 4, 84.0, fifths=2, mode="major", end_bpm_quarter=78.0)
    s4 = b.add_bars(4, 4, 4, 70.0, fifths=2, mode="major", end_bpm_quarter=56.0)

    # Radiant tutti melody DOUBLED across Violin I, Flute I (octave/unison halo) & Oboe I!
    maestoso_melody = [
        (74, H, 104, False),
        (78, Q, 106, False),
        (81, Q, 110, False),  # Bar 17: D5 - F#5 - A5
        (83, H, 112, False),
        (81, Q, 108, False),
        (79, Q, 104, False),  # Bar 18: B5 - A5 - G5
        (78, DQ, 106, False),
        (76, E, 102, False),
        (74, H, 100, False),  # Bar 19: F#5 - E5 - D5
        (76, H, 102, False),
        (73, H, 96, False),  # Bar 20: E5 - C#5
    ]
    b.phrase(VIOLIN_1, s3, maestoso_melody)
    b.phrase(
        FLUTE_1,
        s3,
        [(p + 12 if p <= 81 else p, d, min(112, v + 2), det) for p, d, v, det in maestoso_melody],
    )
    b.phrase(OBOE_1, s3, [(p, d, max(88, v - 6), det) for p, d, v, det in maestoso_melody])

    # Violin II plays rich DIVISI two-voice harmony in Maestoso (voice=1 & voice=2)!
    b.phrase(
        VIOLIN_2,
        s3,
        [
            (69, H, 96, False),
            (74, H, 100, False),  # Voice 1: A4 - D5
            (74, H, 102, False),
            (71, H, 98, False),  # D5 - B4
            (74, H, 98, False),
            (69, H, 94, False),  # D5 - A4
            (71, H, 96, False),
            (69, H, 90, False),  # B4 - A4
        ],
        voice=1,
    )
    b.phrase(
        VIOLIN_2,
        s3,
        [
            (66, H, 92, False),
            (69, H, 96, False),  # Voice 2: F#4 - A4
            (67, H, 98, False),
            (67, H, 94, False),  # G4 - G4
            (66, H, 94, False),
            (66, H, 90, False),  # F#4 - F#4
            (64, H, 92, False),
            (64, H, 88, False),  # E4 - E4
        ],
        voice=2,
    )

    # Viola, Cello, Bass, Clarinet, Bassoon surging harmonic body in Maestoso
    b.phrase(
        VIOLA_1,
        s3,
        [
            (62, W, 96, False),
            (62, H, 100, False),
            (59, H, 96, False),
            (62, W, 96, False),
            (61, H, 94, False),
            (57, H, 90, False),
        ],
    )
    b.phrase(
        CELLO_1,
        s3,
        [
            (50, H, 100, False),
            (54, H, 102, False),
            (55, H, 104, False),
            (59, H, 100, False),
            (57, H, 100, False),
            (54, H, 96, False),
            (57, H, 98, False),
            (52, H, 92, False),
        ],
    )
    b.phrase(
        BASS_1,
        s3,
        [(38, W, 102, False), (43, W, 104, False), (42, W, 100, False), (45, W, 100, False)],
    )
    b.phrase(
        CLARINET_1,
        s3,
        [
            (66, H, 92, False),
            (69, H, 96, False),
            (71, H, 98, False),
            (67, H, 94, False),
            (69, H, 94, False),
            (66, H, 90, False),
            (69, H, 92, False),
            (67, H, 88, False),
        ],
    )
    b.phrase(
        BASSOON_1,
        s3,
        [(50, W, 94, False), (55, W, 96, False), (54, W, 94, False), (57, W, 92, False)],
    )

    # Noble Horns + radiant Trumpet I brass chorus in Maestoso
    b.phrase(
        HORN_1,
        s3,
        [(66, W, 96, False), (67, W, 100, False), (66, W, 96, False), (64, W, 92, False)],
    )
    b.phrase(
        HORN_2,
        s3,
        [(62, W, 92, False), (59, W, 96, False), (62, W, 92, False), (57, W, 88, False)],
    )
    b.phrase(
        TRUMPET_1,
        s3,
        [
            (69, H, 98, False),
            (74, H, 102, False),
            (74, H, 104, False),
            (None, H, 0, False),
            (74, H, 100, False),
            (None, H, 0, False),
            (73, H, 94, False),
            (None, H, 0, False),
        ],
    )
    b.phrase(
        TIMPANI_1,
        s3,
        [
            (50, Q, 104, True),
            (None, DH, 0, False),
            (43, Q, 102, True),
            (None, DH, 0, False),
            (50, Q, 98, True),
            (None, DH, 0, False),
            (45, H, 96, True),
            (45, H, 88, True),
        ],
    )
    b.phrase(
        HARP_1,
        s3,
        [
            (50, E, 88, False),
            (57, E, 90, False),
            (62, E, 92, False),
            (66, E, 94, False),
            (69, E, 94, False),
            (74, E, 92, False),
            (78, Q, 90, False),
            (55, E, 88, False),
            (59, E, 90, False),
            (62, E, 92, False),
            (67, E, 94, False),
            (71, E, 94, False),
            (74, E, 92, False),
            (79, Q, 90, False),
        ],
    )

    # =========================================================================
    # Bars 21-24 — Tranquillo coda: hushed pp strings + shimmering harp & horn
    # =========================================================================
    b.phrase(
        VIOLIN_1,
        s4,
        [
            (74, H, 74, False),
            (78, H, 68, False),  # Bar 21: D5 - F#5
            (81, H, 64, False),
            (78, H, 56, False),  # Bar 22: A5 - F#5
            (78, W, 50, False),  # Bar 23: F#5 glowing pp
            (78, W, 42, False),  # Bar 24: F#5 dissolve
        ],
    )
    b.phrase(
        VIOLIN_2,
        s4,
        [(69, W, 62, False), (69, W, 54, False), (74, W, 46, False), (74, W, 38, False)],
        voice=1,
    )
    b.phrase(
        VIOLIN_2,
        s4,
        [(66, W, 58, False), (66, W, 50, False), (69, W, 44, False), (69, W, 36, False)],
        voice=2,
    )
    b.phrase(
        VIOLA_1,
        s4,
        [(62, W, 60, False), (62, W, 52, False), (66, W, 46, False), (66, W, 38, False)],
    )
    b.phrase(
        CELLO_1,
        s4,
        [
            (50, H, 64, False),
            (57, H, 58, False),
            (54, W, 52, False),
            (50, W, 46, False),
            (50, W, 38, False),
        ],
    )
    b.phrase(
        BASS_1,
        s4,
        [(38, W, 60, False), (38, W, 50, False), (38, W, 44, False), (38, W, 36, False)],
    )
    b.phrase(
        HORN_1,
        s4,
        [(62, W, 54, False), (62, W, 46, False), (None, W, 0, False), (None, W, 0, False)],
    )
    b.phrase(
        HARP_1,
        s4 + 2 * W,
        [
            (50, Q, 54, False),
            (57, Q, 52, False),
            (62, Q, 50, False),
            (66, Q, 48, False),
            (69, H, 46, False),
            (74, H, 42, False),
        ],
    )
    b.phrase(TIMPANI_1, s4, [(50, H, 68, True), (None, H, 0, False)])

    return b.build(include_unselected_decoys=include_unselected_decoys)


def make_long_benchmark_score(duration_minutes: float = 10.5) -> Score:
    """Synthesize a valid 10+ minute full-orchestra Score for CPU/RAM/disk/cache benchmarking.

    Reuses purely synthetic original motifs across all 14 orchestral chairs (32 physical players
    under the default orchestra preset) with varied keys, meters, dynamics and textures.
    """
    if duration_minutes <= 0.1:
        raise ValueError("duration_minutes must exceed 0.1")
    target_s = duration_minutes * 60.0
    b = _ScoreBuilder()
    Q = PPQ
    H = PPQ * 2
    W = PPQ * 4

    cycle = 0
    while b._time < target_s:
        # Alternate 4-bar lyrical 3/4 and 4-bar energetic 4/4 cycles across contrasting transpositions.
        transpose = (0, 2, -2, 3, -3, 5)[cycle % 6]
        if cycle % 2 == 0:
            s = b.add_bars(4, 3, 4, 72.0, fifths=0, mode="major")
            DH = PPQ * 3
            v1_line = [
                (69 + transpose, H, 76, False),
                (72 + transpose, Q, 80, False),
                (76 + transpose, Q, 84, False),
                (74 + transpose, H, 78, False),
                (72 + transpose, H, 76, False),
                (71 + transpose, Q, 74, False),
                (69 + transpose, DH, 70, False),
            ]
            b.phrase(VIOLIN_1, s, v1_line)
            b.phrase(
                VIOLIN_2,
                s,
                [
                    (64 + transpose, DH, 68, False),
                    (67 + transpose, DH, 72, False),
                    (65 + transpose, DH, 70, False),
                    (64 + transpose, DH, 66, False),
                ],
            )
            b.phrase(
                VIOLA_1,
                s,
                [
                    (60 + transpose, DH, 66, False),
                    (59 + transpose, DH, 68, False),
                    (60 + transpose, DH, 68, False),
                    (57 + transpose, DH, 64, False),
                ],
            )
            b.phrase(
                CELLO_1,
                s,
                [
                    (50 + transpose, DH, 70, False),
                    (52 + transpose, DH, 72, False),
                    (53 + transpose, DH, 72, False),
                    (50 + transpose, DH, 68, False),
                ],
            )
            b.phrase(
                BASS_1,
                s,
                [
                    (38 + transpose, DH, 68, False),
                    (45 + transpose, DH, 68, False),
                    (41 + transpose, DH, 66, False),
                    (38 + transpose, DH, 64, False),
                ],
            )
            b.phrase(
                HORN_1,
                s,
                [
                    (62 + transpose, DH, 64, False),
                    (64 + transpose, DH, 66, False),
                    (62 + transpose, DH, 64, False),
                    (62 + transpose, DH, 58, False),
                ],
            )
            b.phrase(
                OBOE_1,
                s + DH,
                [
                    (76 + transpose, H, 74, False),
                    (74 + transpose, Q, 72, False),
                    (72 + transpose, DH, 68, False),
                ],
            )
            b.phrase(
                HARP_1,
                s,
                [
                    (50 + transpose, Q, 58, False),
                    (57 + transpose, Q, 60, False),
                    (62 + transpose, Q, 60, False),
                ],
            )
        else:
            s = b.add_bars(4, 4, 4, 108.0, fifths=1, mode="major")
            b.phrase(
                VIOLIN_1,
                s,
                [
                    (74 + transpose, Q, 90, True),
                    (76 + transpose, Q, 92, True),
                    (78 + transpose, H, 96, False),
                    (81 + transpose, Q, 98, False),
                    (79 + transpose, Q, 94, False),
                    (78 + transpose, H, 92, False),
                    (76 + transpose, Q, 90, True),
                    (74 + transpose, Q, 88, True),
                    (73 + transpose, H, 88, False),
                    (74 + transpose, W, 84, False),
                ],
            )
            b.phrase(
                VIOLIN_2,
                s,
                [
                    (69 + transpose, H, 84, False),
                    (71 + transpose, H, 88, False),
                    (74 + transpose, W, 90, False),
                    (71 + transpose, H, 86, False),
                    (69 + transpose, H, 84, False),
                    (66 + transpose, W, 80, False),
                ],
            )
            b.phrase(
                VIOLA_1,
                s,
                [
                    (62 + transpose, W, 82, False),
                    (66 + transpose, W, 86, False),
                    (64 + transpose, W, 84, False),
                    (62 + transpose, W, 80, False),
                ],
            )
            b.phrase(
                CELLO_1,
                s,
                [
                    (50 + transpose, H, 86, True),
                    (54 + transpose, H, 88, True),
                    (55 + transpose, H, 90, False),
                    (57 + transpose, H, 88, False),
                    (52 + transpose, H, 86, True),
                    (57 + transpose, H, 86, True),
                    (50 + transpose, W, 84, False),
                ],
            )
            b.phrase(
                BASS_1,
                s,
                [
                    (38 + transpose, W, 86, False),
                    (43 + transpose, W, 88, False),
                    (45 + transpose, W, 88, False),
                    (38 + transpose, W, 84, False),
                ],
            )
            b.phrase(
                FLUTE_1,
                s,
                [
                    (86 + transpose, H, 86, False),
                    (88 + transpose, H, 88, False),
                    (90 + transpose, W, 90, False),
                ],
            )
            b.phrase(
                CLARINET_1,
                s,
                [
                    (69 + transpose, W, 80, False),
                    (71 + transpose, W, 82, False),
                    (69 + transpose, W, 80, False),
                    (66 + transpose, W, 76, False),
                ],
            )
            b.phrase(
                BASSOON_1,
                s,
                [
                    (50 + transpose, W, 82, False),
                    (55 + transpose, W, 84, False),
                    (57 + transpose, W, 84, False),
                    (50 + transpose, W, 80, False),
                ],
            )
            b.phrase(
                HORN_2,
                s,
                [
                    (57 + transpose, W, 80, False),
                    (59 + transpose, W, 84, False),
                    (57 + transpose, W, 82, False),
                    (57 + transpose, W, 78, False),
                ],
            )
            b.phrase(
                TRUMPET_1,
                s,
                [
                    (74 + transpose, H, 92, False),
                    (None, H, 0, False),
                    (78 + transpose, H, 94, False),
                    (None, H, 0, False),
                ],
            )
            b.phrase(
                TIMPANI_1,
                s,
                [
                    (50 + transpose, Q, 90, True),
                    (None, Q * 3, 0, False),
                    (45 + transpose, Q, 88, True),
                    (None, Q * 3, 0, False),
                ],
            )
        cycle += 1

    return b.build()
