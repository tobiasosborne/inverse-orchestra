"""Seat independently generated voices in the existing stereo stage."""

import numpy as np

from symphony.performance import PlayerSpec, RoomConfig, StreamingStageMixer

from .events import Player
from .voice import ROLES


def choir(bank, lines, counts, seconds, seed, room, variant, detached, unison):
    if not lines:
        raise ValueError("A choir requires at least one line")
    sr = bank.sample_rate
    seats = []
    stems = {}
    positions = {"S": -0.59, "A": -0.20, "T": 0.20, "B": 0.59}
    for i, line in enumerate(lines):
        role = line.role
        code = ROLES.index(role)
        count = counts[role] if isinstance(counts, dict) else counts
        if not isinstance(count, int) or not 1 <= count <= 32:
            raise ValueError("Expected 1–32 individual singers per section")
        total = 1 if unison else count
        for k in range(total):
            voice_id = f"{role}{i}.{k}"
            rng = np.random.default_rng([seed, i, k, code])
            person = int(rng.integers(0, 2**30))
            pos = np.clip(positions[role] + 0.33 * ((k + 0.5) / total - 0.5), -0.95, 0.95)
            player = Player(
                detune_cents=rng.normal(0, 5),
                tract_shift=rng.normal(0, 0.41),
                tilt_db_octave=rng.normal(-0.18, 0.36),
                vibrato_depth=rng.uniform(0.36, 0.72),
                vibrato_rate=rng.uniform(0.91, 1.12),
                attack_scale=rng.uniform(0.82, 1.18),
                glide_scale=rng.uniform(0.84, 1.12),
                breath_level=rng.uniform(0.6, 1.05),
            )
            if unison:
                player = Player(vibrato_depth=0.54)
            stem = bank.solo(
                line,
                seconds=seconds,
                seed=person,
                player=player,
                variant=variant,
                detached=detached,
                chorus=not unison,
            )
            stems[voice_id] = stem / np.float32(np.sqrt(total * len(lines)))
            seats.append(
                PlayerSpec(
                    voice_id,
                    f"{role}{i}",
                    12 + int(code >= 2),
                    i + 1,
                    k,
                    total,
                    "Voice" if code < 2 else "Low voices",
                    seed=person,
                    stage_x=float(pos),
                    stage_y=0.66,
                )
            )
    config = room if isinstance(room, RoomConfig) else RoomConfig()
    mixer = StreamingStageMixer(tuple(seats), config, sr, room_enabled=room is not False)
    width = sr * 3
    count = round(seconds * sr)
    mix = np.empty((count, 2), np.float32)
    for lo in range(0, count, width):
        hi = min(count, lo + width)
        mix[lo:hi] = mixer.process_block({name: x[lo:hi] for name, x in stems.items()}, hi - lo)
    return mix
