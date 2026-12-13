"""Plan a Score with the existing conductor and stream it through measured percussion."""

from dataclasses import dataclass

import numpy as np

from symphony.performance import StreamingStageMixer, build_conductor_map, build_roster
from symphony.performance.planner import plan_player_events


@dataclass(frozen=True)
class Block:
    start: int
    audio: np.ndarray
    dry: dict[str, np.ndarray]
    decisions: tuple[dict, ...]


def blocks(score, model, config, *, rolls=None, fallback=False):
    """Emit the stereo stage mix and player contributions, retaining ringing tails.

    Rolls map (chair code, written start tick, concert MIDI pitch) to strikes
    per second. A score has no roll field, so no length-based guess is made.
    """
    if not score.notes:
        raise ValueError("The score needs at least one note")
    if (model.sample_rate, model.a4_hz) != (config.sample_rate, config.a4_hz):
        raise ValueError("Expected a matching performance rate and tuning")
    rolls = rolls or {}
    roster = build_roster(score, config)
    clock = build_conductor_map(score, config)
    players = tuple(v for chair in score.chairs for v in roster[chair.code])
    plans = []
    used = set()
    for chair in score.chairs:
        for player in roster[chair.code]:
            scheduled = plan_player_events(
                score, chair, player, clock, config, max_release_s=model.backend.max_release_s
            )
            for event in scheduled:
                key = (event.chair_code, event.written_start, event.pitch)
                if key in rolls:
                    used.add(key)
                plans.append((event, player, rolls.get(key)))
    if set(rolls) != used:
        raise ValueError("A requested roll has no matching note")
    plans.sort(key=lambda row: (row[0].support_start_s, row[0].event_key))
    sr = config.sample_rate
    end = max(v.onset_s + v.duration_s for v, _, _ in plans)
    if config.mode == "readback":
        end = max(end, clock.times_s[-1])
    count = round((end + config.tail_seconds) * sr)
    width = round(config.block_seconds * sr)
    mixer = StreamingStageMixer(
        players,
        config.room,
        sr,
        room_enabled=config.toggles.room,
        master_gain=config.master_gain,
        limiter=config.toggles.limiter,
    )
    cursor = 0
    active = []
    for start in range(0, count, width):
        stop = min(count, start + width)
        decisions = []
        dry = {v.player_id: np.zeros(stop - start, np.float32) for v in players}
        while cursor < len(plans) and plans[cursor][0].support_start_s * sr < stop + 0.05 * sr:
            event, player, rate = plans[cursor]
            cursor += 1
            index, y, resolution = model.event(
                event, player, config, roll_hz=rate, fallback=fallback
            )
            if index < start:
                raise ValueError("The planned event starts before its render block")
            active.append((index, player.player_id, y))
            decisions.append(
                {
                    "event": event.event_key,
                    "chair": event.chair_code,
                    "onset_s": event.onset_s,
                    "duration_s": event.duration_s,
                    "pitch": event.pitch,
                    "roll_hz": rate,
                    "voice": resolution.voice_name,
                }
            )
        tails = []
        for index, pid, y in active:
            a, b = max(start, index), min(stop, index + len(y))
            if a < b:
                dry[pid][a - start : b - start] += y[a - index : b - index]
            if index + len(y) > stop:
                tails.append((index, pid, y))
        active = tails
        yield Block(start, mixer.process_block(dry, stop - start), dry, tuple(decisions))
