"""CLI for orchestral section rendering, audition generation, targeted re-renders and benchmarks."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from symphony.performance import (
    MAX_WORKERS_LIMIT,
    BlockCache,
    OrchestraRenderer,
    PerformanceConfig,
    RenderToggles,
    RoomConfig,
    make_audition_score,
    make_long_benchmark_score,
)
from symphony.score import Score

DEFAULT_BANK = Path("runs/library/bank.npz")


def _audio_metrics(mix: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute objective acoustic diagnostics for reporting (zero reference dependence)."""
    arr = np.asarray(mix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    rms_l = float(np.sqrt(np.mean(arr[:, 0] ** 2))) if arr.shape[1] >= 1 else 0.0
    rms_r = float(np.sqrt(np.mean(arr[:, 1] ** 2))) if arr.shape[1] >= 2 else rms_l
    crest_db = 20.0 * np.log10(peak / max(rms, 1e-12)) if rms > 0 else 0.0
    # Stereo decorrelation / width indicator: 1 - |corr(L, R)|
    if arr.shape[1] >= 2 and rms_l > 1e-9 and rms_r > 1e-9:
        corr = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])
    else:
        corr = 1.0
    # Short-term dynamic range (95th - 15th percentile of active 200 ms RMS frames in dB)
    win = max(1, round(0.2 * sr))
    mono = arr.mean(axis=1)
    n_win = len(mono) // win
    if n_win >= 4:
        frames = mono[: n_win * win].reshape(n_win, win)
        f_rms = np.sqrt(np.mean(frames * frames, axis=1))
        active = f_rms[f_rms > 1e-5]
        if len(active) >= 4:
            db_vals = 20.0 * np.log10(active)
            dyn_range_db = float(np.percentile(db_vals, 95) - np.percentile(db_vals, 15))
        else:
            dyn_range_db = 0.0
    else:
        dyn_range_db = 0.0
    return {
        "duration_s": round(len(arr) / sr, 3),
        "peak": round(peak, 5),
        "rms_dbfs": round(20.0 * np.log10(max(rms, 1e-12)), 2),
        "crest_db": round(crest_db, 2),
        "lr_balance_db": round(20.0 * np.log10(max(rms_l, 1e-12) / max(rms_r, 1e-12)), 2),
        "lr_correlation": round(corr, 4),
        "dynamic_range_p95_p15_db": round(dyn_range_db, 2),
    }


def _config_from_args(args: argparse.Namespace) -> PerformanceConfig:
    if getattr(args, "config_json", None) is not None:
        base = PerformanceConfig.from_dict(json.loads(Path(args.config_json).read_text()))
    else:
        base = PerformanceConfig()

    bank_path = base.bank_path
    if not getattr(args, "config_json", None) and DEFAULT_BANK.is_file():
        bank_path = str(DEFAULT_BANK)
    if getattr(args, "fallback_only", False):
        bank_path = None
    elif getattr(args, "bank", None) is not None:
        bank_path = str(args.bank)

    toggles = replace(
        base.toggles,
        room=not getattr(args, "no_room", False)
        if getattr(args, "no_room", False)
        else base.toggles.room,
        physical_transitions=(
            False if getattr(args, "no_transitions", False) else base.toggles.physical_transitions
        ),
        gestures=False if getattr(args, "no_gestures", False) else base.toggles.gestures,
        humanize_timing=False
        if getattr(args, "no_humanize", False)
        else base.toggles.humanize_timing,
        humanize_tuning=False
        if getattr(args, "no_humanize", False)
        else base.toggles.humanize_tuning,
        humanize_vibrato=False
        if getattr(args, "no_humanize", False)
        else base.toggles.humanize_vibrato,
        humanize_timbre=False
        if getattr(args, "no_humanize", False)
        else base.toggles.humanize_timbre,
        phrase_timing=(
            False if getattr(args, "no_phrase_timing", False) else base.toggles.phrase_timing
        ),
        phrase_dynamics=(
            False if getattr(args, "no_phrase_dynamics", False) else base.toggles.phrase_dynamics
        ),
        use_score_velocities=(
            False
            if getattr(args, "ignore_score_velocities", False)
            else base.toggles.use_score_velocities
        ),
        limiter=True if getattr(args, "limiter", False) else base.toggles.limiter,
    )

    room = replace(
        base.room,
        seating=getattr(args, "seating", None) or base.room.seating,
        wet=args.room_wet if getattr(args, "room_wet", None) is not None else base.room.wet,
        rt60_mid_s=args.rt60 if getattr(args, "rt60", None) is not None else base.room.rt60_mid_s,
        rt60_low_s=(
            round(args.rt60 * 1.17, 3)
            if getattr(args, "rt60", None) is not None
            else base.room.rt60_low_s
        ),
        rt60_high_s=(
            round(args.rt60 * 0.66, 3)
            if getattr(args, "rt60", None) is not None
            else base.room.rt60_high_s
        ),
    )

    return replace(
        base,
        mode=getattr(args, "mode", None) or base.mode,
        sample_rate=getattr(args, "sample_rate", None) or base.sample_rate,
        a4_hz=getattr(args, "a4_hz", None) or base.a4_hz,
        seed=args.seed if getattr(args, "seed", None) is not None else base.seed,
        preset=getattr(args, "preset", None) or base.preset,
        bank_path=bank_path,
        allow_fallback=base.allow_fallback and not getattr(args, "strict_library", False),
        block_seconds=(
            args.block_seconds
            if getattr(args, "block_seconds", None) is not None
            else base.block_seconds
        ),
        max_workers=min(
            MAX_WORKERS_LIMIT,
            args.workers if getattr(args, "workers", None) is not None else base.max_workers,
        ),
        cache_dir=str(args.cache_dir)
        if getattr(args, "cache_dir", None) is not None
        else base.cache_dir,
        toggles=toggles,
        room=room,
    )


def _add_synthesis_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bank", type=Path, default=None, help="Path to compiled iowa-v1 .npz bank")
    p.add_argument(
        "--fallback-only", action="store_true", help="Disable library bank; use fallback only"
    )
    p.add_argument("--sample-rate", type=int, default=24000)
    p.add_argument("--a4-hz", type=float, default=440.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--workers", type=int, default=4, help=f"CPU worker threads (1..{MAX_WORKERS_LIMIT})"
    )
    p.add_argument("--block-seconds", type=float, default=12.0)
    p.add_argument("--cache-dir", type=Path, default=None)


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    _add_synthesis_flags(p)
    p.add_argument("--mode", choices=["performance", "readback"], default="readback")
    p.add_argument(
        "--strict-library", action="store_true", help="Fail if any instrument lacks a library voice"
    )
    p.add_argument(
        "--preset",
        choices=["orchestra", "chamber_orchestra", "chamber", "solo"],
        default="orchestra",
    )
    p.add_argument("--seating", choices=["european", "american"], default="european")
    p.add_argument("--room-wet", type=float, default=None)
    p.add_argument("--rt60", type=float, default=None)
    p.add_argument("--no-room", action="store_true")
    p.add_argument("--no-transitions", action="store_true")
    p.add_argument("--no-gestures", action="store_true")
    p.add_argument("--no-humanize", action="store_true")
    p.add_argument("--no-phrase-timing", action="store_true")
    p.add_argument("--no-phrase-dynamics", action="store_true")
    p.add_argument("--ignore-score-velocities", action="store_true")
    p.add_argument("--limiter", action="store_true")
    p.add_argument("--config-json", type=Path, default=None)


def cmd_render(args: argparse.Namespace) -> None:
    score = Score.load(args.score)
    cfg = _config_from_args(args)
    renderer = OrchestraRenderer(cfg)
    result = renderer.render(
        score,
        output_dir=args.out,
        write_wav=True,
        write_chair_stems=args.save_chair_stems,
        write_player_stems=args.save_player_stems,
        return_audio=not args.stream_only,
        return_chair_stems=False,
        return_player_stems=False,
        normalize_peak=args.normalize_peak,
    )
    summary = {
        "mode": result.manifest.mode,
        "mix_sha256": result.manifest.mix_sha256,
        "output_files": result.output_files,
        "library_chairs": list(result.manifest.library_chairs),
        "fallback_chairs": list(result.manifest.fallback_chairs),
        "stats": result.manifest.to_dict()["stats"],
    }
    if result.mix is not None:
        summary["audio"] = _audio_metrics(result.mix, result.sample_rate)
    print(json.dumps(summary, indent=2))


def cmd_window(args: argparse.Namespace) -> None:
    score = Score.load(args.score)
    cfg = _config_from_args(args)
    renderer = OrchestraRenderer(cfg)
    result = renderer.render_window(
        score,
        args.start,
        args.end,
        output_dir=args.out,
        write_wav=True,
        return_audio=True,
        return_chair_stems=False,
    )
    summary = {
        "window": [result.manifest.window_start_s, result.manifest.window_end_s],
        "mix_sha256": result.manifest.mix_sha256,
        "output_files": result.output_files,
        "stats": result.manifest.to_dict()["stats"],
        "audio": _audio_metrics(result.mix, result.sample_rate) if result.mix is not None else {},
    }
    print(json.dumps(summary, indent=2))


def cmd_audition(args: argparse.Namespace) -> None:
    """Render the original contrasting orchestral audition miniature & diagnostic ablations."""
    out_root = Path(args.out)
    if out_root.exists() and (not out_root.is_dir() or any(out_root.iterdir())):
        raise FileExistsError(f"Choose an empty output folder: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)
    score = make_audition_score()
    score_path = out_root / "audition_score.json"
    score.save(score_path)

    bank_path: str | None = None
    if not args.fallback_only:
        candidate = args.bank if args.bank is not None else DEFAULT_BANK
        if candidate.is_file():
            bank_path = str(candidate)
        elif args.bank is not None:
            raise FileNotFoundError(candidate)

    cache_dir = (
        str(args.cache_dir) if args.cache_dir is not None else str(Path("runs/section-play/cache"))
    )
    workers = min(MAX_WORKERS_LIMIT, args.workers)

    base_cfg = PerformanceConfig(
        mode="readback",
        sample_rate=args.sample_rate,
        a4_hz=args.a4_hz,
        seed=args.seed,
        preset="orchestra",
        bank_path=bank_path,
        allow_fallback=True,
        block_seconds=args.block_seconds,
        max_workers=workers,
        cache_dir=cache_dir,
        toggles=RenderToggles(limiter=True),
        room=RoomConfig(seating=args.seating),
    )

    variants: list[tuple[str, str, PerformanceConfig]] = [
        (
            "01_readback_orchestra",
            "Full orchestra readback (European seating, 6/6/4/4/3 strings, learned library + honest fallback timpani/harp)",
            base_cfg,
        ),
        (
            "02_performance_mode",
            "Performance timing mode (uses only Attack.start/end of selected written events)",
            replace(base_cfg, mode="performance"),
        ),
        (
            "03_solo_per_desk",
            "Soloist-per-desk control (section_size=1 everywhere, same notes & room)",
            replace(base_cfg, preset="solo"),
        ),
        (
            "04_no_transitions_mechanical",
            "Mechanical control (physical transitions, gestures, humanization and phrase rubato off)",
            replace(
                base_cfg,
                toggles=RenderToggles(
                    humanize_timing=False,
                    humanize_tuning=False,
                    humanize_vibrato=False,
                    humanize_timbre=False,
                    phrase_timing=False,
                    phrase_dynamics=False,
                    physical_transitions=False,
                    gestures=False,
                    room=True,
                    limiter=True,
                ),
            ),
        ),
        (
            "05_dry_no_room",
            "Dry stereo reference (same cached dry players, room=False)",
            replace(base_cfg, toggles=replace(base_cfg.toggles, room=False)),
        ),
        (
            "06_american_seating",
            "American seating comparison (same cached dry players, Violin I & II on left)",
            replace(base_cfg, room=replace(base_cfg.room, seating="american")),
        ),
        (
            "07_pure_fallback",
            "Asset-free deterministic fallback (bank_path=None, zero local asset dependency)",
            replace(base_cfg, bank_path=None),
        ),
    ]

    report: dict[str, Any] = {
        "title": "Arioso e Scherzino (Original Orchestral Audition)",
        "bank_path": bank_path,
        "score_path": str(score_path),
        "n_bars": len(score.bars),
        "n_chairs": len(score.chairs),
        "n_written_notes": len(score.notes),
        "variants": {},
    }

    # Keep one primary renderer for cache-warmed library variants, plus fallback renderer.
    primary_renderer = OrchestraRenderer(base_cfg)
    raw_mixes: dict[str, np.ndarray] = {}

    for name, desc, cfg in variants:
        v_dir = out_root / name
        renderer = (
            primary_renderer if cfg.bank_path == base_cfg.bank_path else OrchestraRenderer(cfg)
        )
        res = renderer.render(
            score,
            output_dir=v_dir,
            write_wav=False,
            write_chair_stems=(name == "01_readback_orchestra" and args.save_chair_stems),
            return_audio=True,
            return_chair_stems=False,
            config_override=cfg,
        )
        assert res.mix is not None
        raw_mixes[name] = res.mix
        report["variants"][name] = {
            "description": desc,
            "manifest_path": res.output_files["manifest"],
            "raw_mix_sha256": res.manifest.mix_sha256,
            "library_sha256": res.manifest.library_sha256,
            "n_players": res.manifest.n_players,
            "n_rendered_player_notes": res.manifest.n_rendered_player_notes,
            "library_chairs": list(res.manifest.library_chairs),
            "fallback_chairs": list(res.manifest.fallback_chairs),
            "stats": res.manifest.to_dict()["stats"],
            "audio_raw": _audio_metrics(res.mix, res.sample_rate),
        }

    # Apply one common linear loudness gain across all audition WAVs for fair A/B listening.
    global_peak = max(float(np.max(np.abs(m))) for m in raw_mixes.values())
    common_gain = 0.89 / max(global_peak, 1e-8)
    report["common_audition_gain"] = round(common_gain, 6)
    for name, mix in raw_mixes.items():
        wav_path = out_root / f"{name}.wav"
        scaled = np.clip(mix * common_gain, -1.0, 1.0).astype(np.float32)
        sf.write(wav_path, scaled, args.sample_rate, subtype="PCM_24")
        report["variants"][name]["wav_path"] = str(wav_path)
        report["variants"][name]["audio_normalized"] = _audio_metrics(scaled, args.sample_rate)

    # Also test a targeted 6-second window re-render on the cantabile/scherzando boundary!
    win_res = primary_renderer.render_window(
        score,
        19.0,
        25.0,
        output_dir=out_root / "08_targeted_window_19_25s",
        write_wav=True,
        return_audio=True,
        return_chair_stems=False,
    )
    assert win_res.mix is not None
    full_ref = raw_mixes["01_readback_orchestra"]
    i0, i1 = round(19.0 * args.sample_rate), round(25.0 * args.sample_rate)
    win_max_err = float(np.max(np.abs(win_res.mix - full_ref[i0:i1])))
    report["targeted_window_check"] = {
        "window_s": [19.0, 25.0],
        "max_abs_diff_vs_full": round(win_max_err, 6),
        "stats": win_res.manifest.to_dict()["stats"],
    }

    report_path = out_root / "audition_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Measure real 10+ minute orchestral streaming cost, memory, cache reuse and edit latency."""
    out_root = Path(args.out)
    if out_root.exists() and (not out_root.is_dir() or any(out_root.iterdir())):
        raise FileExistsError(f"Choose an empty output folder: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir is not None
        else Path("runs/section-play/bench_cache")
    )
    # Clean benchmark cache for honest cold-start measurement.
    if cache_dir.exists() and args.clean_cache:
        BlockCache(cache_dir).clear()

    bank_path: str | None = None
    if not args.fallback_only:
        candidate = args.bank if args.bank is not None else DEFAULT_BANK
        if candidate.is_file():
            bank_path = str(candidate)
        elif args.bank is not None:
            raise FileNotFoundError(candidate)

    score = make_long_benchmark_score(args.minutes)
    cfg = PerformanceConfig(
        mode="readback",
        sample_rate=args.sample_rate,
        a4_hz=args.a4_hz,
        seed=args.seed,
        preset=args.preset,
        bank_path=bank_path,
        allow_fallback=True,
        block_seconds=args.block_seconds,
        max_workers=min(MAX_WORKERS_LIMIT, args.workers),
        cache_dir=str(cache_dir),
        toggles=RenderToggles(limiter=True),
        room=RoomConfig(seating=args.seating),
    )
    renderer = OrchestraRenderer(cfg)

    # 1. Cold full streaming render to WAV (return_audio=False for bounded RAM).
    cold = renderer.render(
        score,
        output_dir=out_root / "cold",
        write_wav=True,
        return_audio=False,
        return_chair_stems=False,
    )

    # 2. Room-only change re-render (e.g. seating american + different RT60 -> 100% dry cache hit!).
    room_cfg = replace(cfg, room=replace(cfg.room, seating="american", wet=0.40))
    warm_room = renderer.render(
        score,
        output_dir=out_root / "warm_room_edit",
        write_wav=True,
        return_audio=False,
        return_chair_stems=False,
        config_override=room_cfg,
    )

    # 3. Single-note pitch edit in Violin I near the middle of the 10+ minute score!
    mid_idx = next(
        i
        for i, (w, a) in enumerate(score.rows())
        if a.chair.code == "S08D01" and score.time(w.start) >= score.time(score.bars[-1].stop) * 0.5
    )
    target_w = score.notes[mid_idx]
    target_a = score.attacks[target_w.attack]
    edited_attacks = list(score.attacks)
    edited_attacks[target_w.attack] = replace(target_a, pitch=min(96, target_a.pitch + 2))
    edited_score = replace(score, attacks=tuple(edited_attacks))
    note_edit = renderer.render(
        edited_score,
        output_dir=out_root / "single_note_edit",
        write_wav=True,
        return_audio=False,
        return_chair_stems=False,
    )

    # 4. Targeted 6-second audition window right around that edited note!
    edit_t = float(score.time(target_w.start))
    win_start = max(0.0, edit_t - 2.0)
    win_end = edit_t + 4.0
    targeted = renderer.render_window(
        edited_score,
        win_start,
        win_end,
        output_dir=out_root / "targeted_window",
        write_wav=True,
        return_audio=True,
        return_chair_stems=False,
    )

    bench = {
        "duration_minutes_requested": args.minutes,
        "actual_duration_s": cold.manifest.total_duration_s,
        "sample_rate": cfg.sample_rate,
        "workers": cfg.max_workers,
        "block_seconds": cfg.block_seconds,
        "bank_path": bank_path,
        "n_bars": len(score.bars),
        "n_chairs": cold.manifest.n_chairs,
        "n_players": cold.manifest.n_players,
        "n_written_notes": cold.manifest.n_written_notes,
        "n_rendered_player_notes": cold.manifest.n_rendered_player_notes,
        "library_chairs": list(cold.manifest.library_chairs),
        "fallback_chairs": list(cold.manifest.fallback_chairs),
        "initial_full_stream"
        if cold.manifest.stats.cache_hits
        else "cold_full_stream": cold.manifest.to_dict()["stats"],
        "warm_room_change": warm_room.manifest.to_dict()["stats"],
        "single_note_edit_full": note_edit.manifest.to_dict()["stats"],
        "targeted_6s_window": {
            "window_s": [round(win_start, 2), round(win_end, 2)],
            **targeted.manifest.to_dict()["stats"],
        },
        "cache_disk_mb": round(cold.manifest.stats.cache_bytes / (1024.0 * 1024.0), 2),
        "mix_wav_mb": round(Path(cold.output_files["mix"]).stat().st_size / (1024.0 * 1024.0), 2),
    }
    report_path = out_root / "benchmark_report.json"
    report_path.write_text(json.dumps(bench, indent=2, sort_keys=True) + "\n")
    print(json.dumps(bench, indent=2))


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ren = sub.add_parser("render", help="Render a symphony.score.Score JSON file")
    p_ren.add_argument("score", type=Path)
    p_ren.add_argument("-o", "--out", type=Path, default=Path("outputs/section-play/render"))
    p_ren.add_argument("--save-chair-stems", action="store_true")
    p_ren.add_argument("--save-player-stems", action="store_true")
    p_ren.add_argument("--stream-only", action="store_true", help="Stream to WAV with minimal RAM")
    p_ren.add_argument("--normalize-peak", type=float, default=None)
    # Leave config values alone unless the user passes an explicit override.
    defaults = {
        "mode": None,
        "preset": None,
        "workers": None,
        "seed": None,
        "sample_rate": None,
        "a4_hz": None,
        "block_seconds": None,
        "seating": None,
    }
    _add_common_flags(p_ren)
    p_ren.set_defaults(**defaults)
    p_ren.set_defaults(func=cmd_render)

    p_win = sub.add_parser("window", help="Targeted re-render of a [start, end] time window")
    p_win.add_argument("score", type=Path)
    p_win.add_argument("--start", type=float, required=True)
    p_win.add_argument("--end", type=float, required=True)
    p_win.add_argument("-o", "--out", type=Path, default=Path("outputs/section-play/window"))
    _add_common_flags(p_win)
    p_win.set_defaults(**defaults)
    p_win.set_defaults(func=cmd_window)

    p_aud = sub.add_parser(
        "audition", help="Render the original contrasting orchestral audition piece"
    )
    p_aud.add_argument("-o", "--out", type=Path, default=Path("outputs/section-play/audition"))
    p_aud.add_argument("--save-chair-stems", action="store_true")
    _add_synthesis_flags(p_aud)
    p_aud.set_defaults(seating="european")
    p_aud.set_defaults(func=cmd_audition)

    p_ben = sub.add_parser(
        "benchmark", help="Run a 10+ minute full-orchestra CPU/RAM/cache benchmark"
    )
    p_ben.add_argument("--minutes", type=float, default=10.5)
    p_ben.add_argument("-o", "--out", type=Path, default=Path("outputs/section-play/benchmark"))
    p_ben.add_argument("--clean-cache", action="store_true")
    _add_synthesis_flags(p_ben)
    p_ben.add_argument(
        "--preset",
        choices=["orchestra", "chamber_orchestra", "chamber", "solo"],
        default="orchestra",
    )
    p_ben.set_defaults(seating="european")
    p_ben.set_defaults(func=cmd_benchmark)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
