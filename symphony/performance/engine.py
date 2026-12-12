"""Orchestral rendering engine: parallel block synthesis, caching, streaming & targeted windows."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from symphony.engraving import score_hash
from symphony.score import Score

from .cache import BlockCache, block_cache_key
from .config import PERFORMANCE_VERSION, PerformanceConfig, PlayerSpec
from .fallback import AcousticBackend
from .planner import ScheduledEvent, build_conductor_map, plan_player_events
from .room import StreamingStageMixer
from .roster import build_roster
from .synth import EventVoice, render_player_block

# Read-only worker context populated before forking or via spawn initializer.
_WORKER_BACKEND: AcousticBackend | None = None
_WORKER_CONFIG: PerformanceConfig | None = None
_WORKER_PLAYERS: tuple[PlayerSpec, ...] = ()
_WORKER_SCHEDULE: dict[str, tuple[ScheduledEvent, ...]] = {}


def _init_spawn_worker(
    cfg: PerformanceConfig,
    players: tuple[PlayerSpec, ...],
    schedule: dict[str, tuple[ScheduledEvent, ...]],
) -> None:
    global _WORKER_BACKEND, _WORKER_CONFIG, _WORKER_PLAYERS, _WORKER_SCHEDULE
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    _WORKER_CONFIG = cfg
    _WORKER_PLAYERS = players
    _WORKER_SCHEDULE = schedule
    _WORKER_BACKEND = AcousticBackend(
        cfg.bank_path,
        sample_rate=cfg.sample_rate,
        a4_hz=cfg.a4_hz,
        allow_fallback=cfg.allow_fallback,
    )


def _run_worker_task(
    task: tuple[int, int, int],
) -> tuple[str, np.ndarray, dict[str, EventVoice]]:
    player_idx, b_lo, b_hi = task
    assert _WORKER_BACKEND is not None and _WORKER_CONFIG is not None
    player = _WORKER_PLAYERS[player_idx]
    evs = _WORKER_SCHEDULE[player.player_id]
    audio, res_map = render_player_block(player, evs, b_lo, b_hi, _WORKER_BACKEND, _WORKER_CONFIG)
    return player.player_id, audio, res_map


def score_digest(score: Score) -> str:
    """Compute a deterministic SHA-256 digest of a symphony.score.Score."""
    return score_hash(score)


def audio_digest(samples: np.ndarray) -> str:
    """Deterministic SHA-256 digest over raw float32 PCM samples."""
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    if sys.platform == "darwin":
        return round(usage / (1024.0 * 1024.0), 2)
    return round(usage / 1024.0, 2)


@dataclass(frozen=True)
class PlayerReceipt:
    """Auditable provenance record for one rendered physical musician."""

    player_id: str
    chair_code: str
    family: str
    role: str
    backend: str
    voice_name: str
    fallback_reason: str | None
    n_events: int
    library_events: int
    fallback_events: int
    stage_x: float
    stage_y: float


@dataclass(frozen=True)
class BlockStats:
    """Resource, caching and timing cost telemetry."""

    total_blocks: int
    player_block_tasks: int
    cache_hits: int
    cache_misses: int
    cache_bytes: int
    wall_seconds: float
    plan_seconds: float
    dry_synth_seconds: float
    room_seconds: float
    peak_rss_mb: float
    realtime_factor: float


@dataclass(frozen=True)
class RenderManifest:
    """Complete auditable manifest for a rendered orchestral performance."""

    version: str
    mode: str
    sample_rate: int
    a4_hz: float
    seed: int
    score_sha256: str
    config_sha256: str
    library_sha256: str | None
    mix_sha256: str
    window_start_s: float
    window_end_s: float
    total_duration_s: float
    n_chairs: int
    n_players: int
    n_written_notes: int
    n_rendered_player_notes: int
    library_chairs: tuple[str, ...]
    fallback_chairs: tuple[str, ...]
    players: tuple[PlayerReceipt, ...]
    stats: BlockStats
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "mode": self.mode,
            "sample_rate": self.sample_rate,
            "a4_hz": self.a4_hz,
            "seed": self.seed,
            "score_sha256": self.score_sha256,
            "config_sha256": self.config_sha256,
            "library_sha256": self.library_sha256,
            "mix_sha256": self.mix_sha256,
            "window_start_s": self.window_start_s,
            "window_end_s": self.window_end_s,
            "total_duration_s": self.total_duration_s,
            "n_chairs": self.n_chairs,
            "n_players": self.n_players,
            "n_written_notes": self.n_written_notes,
            "n_rendered_player_notes": self.n_rendered_player_notes,
            "library_chairs": list(self.library_chairs),
            "fallback_chairs": list(self.fallback_chairs),
            "players": [asdict(p) for p in self.players],
            "stats": asdict(self.stats),
            "config": self.config,
        }

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return dest


@dataclass(frozen=True)
class RenderResult:
    """Rendered orchestral audio, optional dry stems, schedule and auditable manifest."""

    mix: np.ndarray | None
    chair_stems: dict[str, np.ndarray] | None
    player_stems: dict[str, np.ndarray] | None
    manifest: RenderManifest
    sample_rate: int
    output_files: dict[str, str]


class OrchestraRenderer:
    """Reusable, resource-conscious orchestral renderer supporting caching & targeted windows."""

    def __init__(self, config: PerformanceConfig | None = None) -> None:
        self.config = config or PerformanceConfig()
        self.backend = AcousticBackend(
            self.config.bank_path,
            sample_rate=self.config.sample_rate,
            a4_hz=self.config.a4_hz,
            allow_fallback=self.config.allow_fallback,
        )
        self.cache = (
            BlockCache(self.config.cache_dir, max_bytes=self.config.cache_max_bytes)
            if self.config.cache_dir is not None
            else None
        )

    def _plan_all(
        self, score: Score, config: PerformanceConfig, backend: AcousticBackend
    ) -> tuple[
        tuple[PlayerSpec, ...],
        dict[str, tuple[PlayerSpec, ...]],
        dict[str, tuple[ScheduledEvent, ...]],
        float,
    ]:
        conductor = build_conductor_map(score, config)
        roster = build_roster(score, config)
        all_players: list[PlayerSpec] = []
        schedule: dict[str, tuple[ScheduledEvent, ...]] = {}
        max_end_s = (
            float(conductor.times_s[-1])
            if config.mode == "readback" and len(conductor.times_s)
            else 0.0
        )
        max_release_s = backend.max_release_s

        for chair in score.chairs:
            chair_players = roster[chair.code]
            for player in chair_players:
                all_players.append(player)
                events = plan_player_events(
                    score, chair, player, conductor, config, max_release_s=max_release_s
                )
                schedule[player.player_id] = events
                if events:
                    max_end_s = max(max_end_s, max(e.onset_s + e.duration_s for e in events))

        total_s = max(0.05, max_end_s + config.tail_seconds)
        return tuple(all_players), roster, schedule, total_s

    def _render_range(
        self,
        score: Score,
        *,
        window_start_s: float | None = None,
        window_end_s: float | None = None,
        output_dir: str | Path | None = None,
        write_wav: bool = False,
        write_chair_stems: bool = False,
        write_player_stems: bool = False,
        return_audio: bool = True,
        return_chair_stems: bool = False,
        return_player_stems: bool = False,
        normalize_peak: float | None = None,
        config_override: PerformanceConfig | None = None,
    ) -> RenderResult:
        if normalize_peak is not None:
            if not return_audio:
                raise ValueError("Peak normalization requires a buffered mix")
            if not 0 < normalize_peak <= 1:
                raise ValueError("Expected normalized peak in (0,1]")
        t_wall0 = time.perf_counter()
        cfg = config_override or self.config
        if (
            cfg.bank_path != self.config.bank_path
            or cfg.sample_rate != self.config.sample_rate
            or cfg.a4_hz != self.config.a4_hz
            or cfg.allow_fallback != self.config.allow_fallback
        ):
            backend = AcousticBackend(
                cfg.bank_path,
                sample_rate=cfg.sample_rate,
                a4_hz=cfg.a4_hz,
                allow_fallback=cfg.allow_fallback,
            )
        else:
            backend = self.backend

        cache = (
            self.cache
            if (
                cfg.cache_dir == self.config.cache_dir
                and cfg.cache_max_bytes == self.config.cache_max_bytes
            )
            else (
                BlockCache(cfg.cache_dir, max_bytes=cfg.cache_max_bytes)
                if cfg.cache_dir is not None
                else None
            )
        )

        sr = cfg.sample_rate
        t_plan0 = time.perf_counter()
        players, roster, schedule, full_duration_s = self._plan_all(score, cfg, backend)
        plan_seconds = time.perf_counter() - t_plan0

        w_start_s = 0.0 if window_start_s is None else float(window_start_s)
        w_end_s = full_duration_s if window_end_s is None else float(window_end_s)
        if not (0.0 <= w_start_s < w_end_s):
            raise ValueError(f"Invalid render window [{w_start_s}, {w_end_s}]")

        target_start_idx = round(w_start_s * sr)
        target_end_idx = round(w_end_s * sr)
        target_samples = target_end_idx - target_start_idx
        if target_samples <= 0:
            raise ValueError("Render window contains zero samples")

        mixer = StreamingStageMixer(
            players,
            cfg.room,
            sr,
            room_enabled=cfg.toggles.room,
            master_gain=cfg.master_gain,
            limiter=cfg.toggles.limiter,
        )

        # For targeted windows, automatically pre-roll before w_start_s to warm up reverb/early tails.
        pre_roll_s = (
            min(w_start_s, mixer.ir_seconds + 0.08)
            if (window_start_s is not None and cfg.toggles.room)
            else 0.0
        )
        sim_start_idx = max(0, target_start_idx - round(pre_roll_s * sr))

        block_samples = max(1, round(cfg.block_seconds * sr))
        # Align block grid cleanly to global block boundaries so cache keys reuse across targeted windows!
        first_block = sim_start_idx // block_samples
        last_block = (target_end_idx - 1) // block_samples

        # Prepare optional in-memory accumulators (skipped in pure streaming-to-disk mode for low RAM).
        mix_buf = np.zeros((target_samples, 2), dtype=np.float32) if return_audio else None
        chair_bufs = (
            {c.code: np.zeros(target_samples, dtype=np.float32) for c in score.chairs}
            if return_chair_stems
            else None
        )
        player_bufs = (
            {p.player_id: np.zeros(target_samples, dtype=np.float32) for p in players}
            if return_player_stems
            else None
        )

        # Prepare optional streaming WAV outputs on disk.
        out_files: dict[str, str] = {}
        mix_sf: sf.SoundFile | None = None
        chair_sfs: dict[str, sf.SoundFile] = {}
        player_sfs: dict[str, sf.SoundFile] = {}
        out_root: Path | None = None
        if output_dir is not None:
            out_root = Path(output_dir)
            if out_root.exists() and (not out_root.is_dir() or any(out_root.iterdir())):
                raise FileExistsError(f"Choose an empty render destination: {out_root}")
            out_root.mkdir(parents=True, exist_ok=True)
            if write_wav:
                mix_path = out_root / "mix.wav"
                mix_sf = sf.SoundFile(
                    str(mix_path), "w", samplerate=sr, channels=2, subtype="FLOAT"
                )
                out_files["mix"] = str(mix_path)
            if write_chair_stems:
                c_dir = out_root / "stems_chairs"
                c_dir.mkdir(parents=True, exist_ok=True)
                for c in score.chairs:
                    p_path = c_dir / f"{c.code}.wav"
                    chair_sfs[c.code] = sf.SoundFile(
                        str(p_path), "w", samplerate=sr, channels=1, subtype="FLOAT"
                    )
                    out_files[f"chair:{c.code}"] = str(p_path)
            if write_player_stems:
                p_dir = out_root / "stems_players"
                p_dir.mkdir(parents=True, exist_ok=True)
                for p in players:
                    safe = p.player_id.replace(":", "_")
                    p_path = p_dir / f"{safe}.wav"
                    player_sfs[p.player_id] = sf.SoundFile(
                        str(p_path), "w", samplerate=sr, channels=1, subtype="FLOAT"
                    )
                    out_files[f"player:{p.player_id}"] = str(p_path)

        # Keep dry voices that actually reach the requested interval. Tails
        # crossing a block boundary contribute once, even on a partial hit.
        observed: dict[str, dict[str, EventVoice]] = {p.player_id: {} for p in players}

        def record(pid: str, used: dict[str, EventVoice]) -> None:
            for key, event in used.items():
                if event.end > target_start_idx and event.start < target_end_idx:
                    observed[pid][key] = event

        backend_id = backend.library_sha256 or "fallback-only"

        cache_hits = 0
        cache_misses = 0
        player_block_tasks = 0
        dry_synth_seconds = 0.0
        room_seconds = 0.0
        mix_hasher = hashlib.sha256()

        pool: ProcessPoolExecutor | ThreadPoolExecutor | None = None
        use_process_pool = False
        want_parallel = cfg.max_workers > 1 and len(players) > 1
        use_procs_eligible = (
            want_parallel
            and target_samples >= sr * 10
            and len(players) * (last_block - first_block + 1) >= 24
        )

        def ensure_pool() -> tuple[ProcessPoolExecutor | ThreadPoolExecutor | None, bool]:
            nonlocal pool, use_process_pool
            if pool is not None or not want_parallel:
                return pool, use_process_pool
            if use_procs_eligible:
                # Use forkserver on POSIX (zero Python 3.12 fork-deprecation warnings, deadlock-safe)
                # and spawn on Windows.
                method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
                pool = ProcessPoolExecutor(
                    max_workers=cfg.max_workers,
                    mp_context=mp.get_context(method),
                    initializer=_init_spawn_worker,
                    initargs=(cfg, players, schedule),
                )
                use_process_pool = True
                return pool, True
            pool = ThreadPoolExecutor(max_workers=cfg.max_workers)
            use_process_pool = False
            return pool, False

        def synth_local(
            player_idx: int, b_lo: int, b_hi: int
        ) -> tuple[str, np.ndarray, dict[str, EventVoice]]:
            player = players[player_idx]
            evs = schedule[player.player_id]
            audio, res_map = render_player_block(player, evs, b_lo, b_hi, backend, cfg)
            return player.player_id, audio, res_map

        try:
            try:
                for blk_idx in range(first_block, last_block + 1):
                    # Clip global grid block to [0, full_end] while preserving cache-aligned boundaries.
                    b_lo = blk_idx * block_samples
                    b_hi = min(
                        b_lo + block_samples, max(target_end_idx, round(full_duration_s * sr))
                    )
                    # Determine the active simulation slice within this grid block.
                    sim_lo = max(b_lo, sim_start_idx)
                    sim_hi = min(b_hi, target_end_idx)
                    if sim_hi <= sim_lo:
                        continue

                    t_dry0 = time.perf_counter()
                    n_b = b_hi - b_lo
                    block_audio: dict[str, np.ndarray] = {}
                    miss_tasks: list[tuple[int, str | None]] = []

                    # Check content-addressed disk cache first (parent-side, zero worker launch on 100% hit).
                    for p_idx, p in enumerate(players):
                        player_block_tasks += 1
                        evs = schedule[p.player_id]
                        if cache is not None:
                            key = block_cache_key(p, evs, b_lo, b_hi, backend_id, cfg)
                            hit = cache.read_block(key, n_b)
                            if hit is not None:
                                cache_hits += 1
                                block_audio[p.player_id] = hit[0]
                                record(p.player_id, hit[1])
                                continue
                            cache_misses += 1
                            miss_tasks.append((p_idx, key))
                        else:
                            cache_misses += 1
                            miss_tasks.append((p_idx, None))

                    if miss_tasks:
                        key_by_pid = {players[p_idx].player_id: key for p_idx, key in miss_tasks}
                        if len(miss_tasks) >= 2 and want_parallel:
                            active_pool, is_proc = ensure_pool()
                            assert active_pool is not None
                            if is_proc:
                                proc_args = [(p_idx, b_lo, b_hi) for p_idx, _ in miss_tasks]
                                computed = list(active_pool.map(_run_worker_task, proc_args))
                            else:
                                futures = [
                                    active_pool.submit(synth_local, p_idx, b_lo, b_hi)
                                    for p_idx, _ in miss_tasks
                                ]
                                computed = [f.result() for f in futures]
                        else:
                            computed = [synth_local(p_idx, b_lo, b_hi) for p_idx, _ in miss_tasks]
                        for pid, full_blk, res_map in computed:
                            block_audio[pid] = full_blk
                            c_key = key_by_pid[pid]
                            if cache is not None and c_key is not None:
                                cache.put(c_key, full_blk, res_map)
                            record(pid, res_map)
                    dry_synth_seconds += time.perf_counter() - t_dry0

                    rel_lo = sim_lo - b_lo
                    rel_hi = sim_hi - b_lo
                    player_blocks_sim = {
                        p.player_id: block_audio[p.player_id][rel_lo:rel_hi] for p in players
                    }

                    t_rm0 = time.perf_counter()
                    wet_sim = mixer.process_block(player_blocks_sim, sim_hi - sim_lo)
                    room_seconds += time.perf_counter() - t_rm0

                    # Slice out only the part inside [target_start_idx, target_end_idx).
                    out_lo = max(sim_lo, target_start_idx)
                    out_hi = min(sim_hi, target_end_idx)
                    if out_hi <= out_lo:
                        continue
                    sl_sim = slice(out_lo - sim_lo, out_hi - sim_lo)
                    sl_out = slice(out_lo - target_start_idx, out_hi - target_start_idx)

                    wet_chunk = np.ascontiguousarray(wet_sim[sl_sim], dtype=np.float32)
                    mix_hasher.update(wet_chunk.tobytes())
                    if mix_buf is not None:
                        mix_buf[sl_out] = wet_chunk
                    if mix_sf is not None:
                        mix_sf.write(wet_chunk)

                    if chair_bufs is not None or chair_sfs:
                        for c in score.chairs:
                            c_chunk = np.zeros(out_hi - out_lo, dtype=np.float32)
                            for p in roster[c.code]:
                                c_chunk += player_blocks_sim[p.player_id][sl_sim]
                            if chair_bufs is not None:
                                chair_bufs[c.code][sl_out] = c_chunk
                            if c.code in chair_sfs:
                                chair_sfs[c.code].write(c_chunk)

                    if player_bufs is not None or player_sfs:
                        for p in players:
                            p_chunk = player_blocks_sim[p.player_id][sl_sim]
                            if player_bufs is not None:
                                player_bufs[p.player_id][sl_out] = p_chunk
                            if p.player_id in player_sfs:
                                player_sfs[p.player_id].write(p_chunk)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True)
        finally:
            if mix_sf is not None:
                mix_sf.close()
            for handle in chair_sfs.values():
                handle.close()
            for handle in player_sfs.values():
                handle.close()

        # Optional peak normalization applied cleanly ONLY on returned/saved audition WAV if requested.
        if normalize_peak is not None and mix_buf is not None:
            peak = float(np.max(np.abs(mix_buf)))
            if peak > 1e-8:
                scale = float(normalize_peak) / peak
                mix_buf = (mix_buf * scale).astype(np.float32)
                mix_hasher = hashlib.sha256(np.ascontiguousarray(mix_buf).tobytes())
                if write_wav and out_root is not None:
                    sf.write(out_root / "mix.wav", mix_buf, sr, subtype="FLOAT")

        wall_seconds = time.perf_counter() - t_wall0
        rendered_dur = target_samples / sr
        cache_bytes = cache.total_bytes() if cache is not None else 0

        receipts: list[PlayerReceipt] = []
        lib_chairs: set[str] = set()
        fb_chairs: set[str] = set()
        total_player_notes = 0
        written = set()
        for p in players:
            used = observed[p.player_id]
            n_ev = len(used)
            total_player_notes += n_ev
            n_library = sum(event.backend == "library" for event in used.values())
            n_fallback = n_ev - n_library
            if n_library:
                lib_chairs.add(p.chair_code)
            if n_fallback:
                fb_chairs.add(p.chair_code)
            for ev in schedule[p.player_id]:
                if ev.event_key in used:
                    written.add(
                        (ev.chair_code, ev.written_start, ev.written_stop, ev.voice, ev.pitch)
                    )
            engines = {v.backend for v in used.values()}
            names = sorted({v.voice_name for v in used.values()})
            reasons = sorted({v.reason for v in used.values() if v.reason})
            receipts.append(
                PlayerReceipt(
                    player_id=p.player_id,
                    chair_code=p.chair_code,
                    family=p.family,
                    role=p.role,
                    backend="mixed" if len(engines) > 1 else next(iter(engines), "silent"),
                    voice_name=", ".join(names),
                    fallback_reason=" | ".join(reasons) or None,
                    library_events=n_library,
                    fallback_events=n_fallback,
                    n_events=n_ev,
                    stage_x=p.stage_x,
                    stage_y=p.stage_y,
                )
            )

        stats = BlockStats(
            total_blocks=last_block - first_block + 1,
            player_block_tasks=player_block_tasks,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            cache_bytes=cache_bytes,
            wall_seconds=round(wall_seconds, 4),
            plan_seconds=round(plan_seconds, 4),
            dry_synth_seconds=round(dry_synth_seconds, 4),
            room_seconds=round(room_seconds, 4),
            peak_rss_mb=_peak_rss_mb(),
            realtime_factor=round(rendered_dur / max(1e-6, wall_seconds), 2),
        )

        manifest = RenderManifest(
            version=PERFORMANCE_VERSION,
            mode=cfg.mode,
            sample_rate=sr,
            a4_hz=cfg.a4_hz,
            seed=cfg.seed,
            score_sha256=score_digest(score),
            config_sha256=cfg.digest(),
            library_sha256=backend.library_sha256,
            mix_sha256=mix_hasher.hexdigest(),
            window_start_s=round(target_start_idx / sr, 6),
            window_end_s=round(target_end_idx / sr, 6),
            total_duration_s=round(rendered_dur, 6),
            n_chairs=len(score.chairs),
            n_players=len(players),
            n_written_notes=len(written),
            n_rendered_player_notes=total_player_notes,
            library_chairs=tuple(sorted(lib_chairs)),
            fallback_chairs=tuple(sorted(fb_chairs)),
            players=tuple(receipts),
            stats=stats,
            config=cfg.to_dict(),
        )

        if out_root is not None:
            m_path = manifest.save(out_root / "manifest.json")
            out_files["manifest"] = str(m_path)

        return RenderResult(
            mix=mix_buf,
            chair_stems=chair_bufs,
            player_stems=player_bufs,
            manifest=manifest,
            sample_rate=sr,
            output_files=out_files,
        )

    def render(
        self,
        score: Score,
        *,
        output_dir: str | Path | None = None,
        write_wav: bool = False,
        write_chair_stems: bool = False,
        write_player_stems: bool = False,
        return_audio: bool = True,
        return_chair_stems: bool = False,
        return_player_stems: bool = False,
        normalize_peak: float | None = None,
        config_override: PerformanceConfig | None = None,
    ) -> RenderResult:
        """Render the complete score, streaming block-by-block with optional disk caching."""
        return self._render_range(
            score,
            window_start_s=None,
            window_end_s=None,
            output_dir=output_dir,
            write_wav=write_wav,
            write_chair_stems=write_chair_stems,
            write_player_stems=write_player_stems,
            return_audio=return_audio,
            return_chair_stems=return_chair_stems,
            return_player_stems=return_player_stems,
            normalize_peak=normalize_peak,
            config_override=config_override,
        )

    def render_window(
        self,
        score: Score,
        start_s: float,
        end_s: float,
        *,
        output_dir: str | Path | None = None,
        write_wav: bool = False,
        return_audio: bool = True,
        return_chair_stems: bool = False,
        return_player_stems: bool = False,
        config_override: PerformanceConfig | None = None,
    ) -> RenderResult:
        """Fast targeted re-render of [start_s, end_s] with automatic reverb pre-roll."""
        return self._render_range(
            score,
            window_start_s=start_s,
            window_end_s=end_s,
            output_dir=output_dir,
            write_wav=write_wav,
            return_audio=return_audio,
            return_chair_stems=return_chair_stems,
            return_player_stems=return_player_stems,
            config_override=config_override,
        )


def render_score(
    score: Score,
    config: PerformanceConfig | None = None,
    **kwargs: Any,
) -> RenderResult:
    """Convenience function to render a symphony.score.Score with one call."""
    return OrchestraRenderer(config).render(score, **kwargs)


def render_window(
    score: Score,
    start_s: float,
    end_s: float,
    config: PerformanceConfig | None = None,
    **kwargs: Any,
) -> RenderResult:
    """Convenience function for targeted time-window re-rendering."""
    return OrchestraRenderer(config).render_window(score, start_s, end_s, **kwargs)
