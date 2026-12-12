"""Physical dry synthesizer: Library/Fallback envelopes, legato/bow transitions, gestures."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt

from experiments.library.play import Envelope, Note, filters
from symphony.score import PPQ

from .config import PerformanceConfig, PlayerSpec, canonical_json
from .fallback import AcousticBackend, VoiceResolution
from .planner import ScheduledEvent
from .roster import BRASS_NAMES, STRING_NAMES, WIND_NAMES


@lru_cache(maxsize=16)
def _gesture_filters(sr: int) -> dict[str, np.ndarray | None]:
    nyq = sr * 0.48

    def bp(lo: float, hi: float) -> np.ndarray | None:
        if lo >= nyq:
            return None
        return butter(2, (lo, min(hi, nyq)), btype="bandpass", fs=sr, output="sos")

    return {
        "rosin": bp(1450.0, 5400.0),
        "shift": bp(1100.0, 3800.0),
        "breath": bp(480.0, 3100.0),
        "tongue": bp(900.0, 4200.0),
    }


def _note_rng(player_id: str, event_key: str, seed: int, purpose: str) -> np.random.Generator:
    tag = canonical_json([player_id, event_key, seed, purpose])
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _smooth_step(u: np.ndarray) -> np.ndarray:
    c = np.clip(u, 0.0, 1.0)
    return np.sin(0.5 * np.pi * c) ** 2


def _shape_envelope(
    env: Envelope,
    event: ScheduledEvent,
    player: PlayerSpec,
    config: PerformanceConfig,
) -> tuple[Envelope, float]:
    """Refine raw Library/Fallback Envelope with orthogonal vibrato, transitions and messa di voce.

    Returns (refined_envelope, pre_lead_s) where pre_lead_s >= 0 shifts the rendered note start
    earlier so incoming legato crossfades center cleanly across the boundary.
    """
    t = env.time_s.copy()
    f0 = env.f0_hz.copy()
    amps = env.amplitudes.copy()
    noise = env.noise_rms.copy()
    if len(t) < 2:
        return env, 0.0

    toggles = config.toggles
    trans = event.transition
    hold = max(0.02, event.duration_s)
    dt = float(t[1] - t[0])
    n_t = len(t)
    h_idx = np.arange(1, amps.shape[1] + 1, dtype=np.float64)
    log2_h = np.log2(h_idx)

    # 1. Orthogonal expressive vibrato (independent of motion_scale / timbre toggle).
    if (
        toggles.humanize_vibrato
        and event.vibrato_cents is not None
        and event.vibrato_cents > 0.0
        and event.vibrato_hz is not None
        and event.vibrato_hz > 0.0
        and event.articulation != "pizzicato"
    ):
        rng_v = _note_rng(player.player_id, event.event_key, config.seed, "vibrato")
        z_v = gaussian_filter1d(rng_v.standard_normal((n_t, 2)), 2.5, axis=0) * 2.4
        rate_t = event.vibrato_hz * (1.0 + 0.032 * np.clip(z_v[:, 0], -3.0, 3.0))
        phase_v = np.cumsum(rate_t) * (dt * 2.0 * np.pi) + rng_v.uniform(-np.pi, np.pi)
        # Organic bloom after per-player delay, tapering gently into the release tail.
        delay = min(event.vibrato_delay_s, hold * 0.45)
        bloom_w = max(0.08, min(0.22, hold * 0.35))
        bloom = np.clip((t - delay) / bloom_w, 0.0, 1.0)
        bloom = bloom * bloom * (3.0 - 2.0 * bloom)
        # Slight swell at note middle, gentle fade past hold.
        tail_fade = np.clip(1.0 - np.maximum(0.0, t - hold) / 0.14, 0.25, 1.0)
        depth_t = (
            event.vibrato_cents * bloom * tail_fade * (1.0 + 0.12 * np.clip(z_v[:, 1], -2.5, 2.5))
        )
        vib_cents = np.sin(phase_v) * depth_t
        f0 = f0 * np.exp2(np.clip(vib_cents, -65.0, 65.0) / 1200.0)

    # 2. Expressive landing intonation settle (finger finding exact resonance on phrase starts/leaps).
    if (
        toggles.humanize_tuning
        and player.intonation_drift_cents > 0.0
        and player.family in STRING_NAMES
    ):
        rng_i = _note_rng(player.player_id, event.event_key, config.seed, "intonation")
        land_cents = float(
            np.clip(rng_i.normal(0.0, player.intonation_drift_cents * 1.15), -9.0, 9.0)
        )
        settle = land_cents * np.exp(-t / 0.048)
        f0 = f0 * np.exp2(settle / 1200.0)

    # 3. Intra-note messa di voce (gentle breathing bloom on sustained notes).
    if toggles.phrase_dynamics and event.messa_db > 0.0 and hold >= 0.45:
        u_hold = np.clip(t / hold, 0.0, 1.0)
        arch = np.sin(np.pi * u_hold) ** 1.35
        swell_lin = np.power(10.0, (event.messa_db * arch) / 20.0)
        amps *= swell_lin[:, None]
        # Subtle warmth-brightness coupling with bow/breath swell.
        bright_db = 0.28 * event.messa_db * arch[:, None] * (log2_h[None, :] / 4.0)
        amps *= np.power(10.0, np.clip(bright_db, -2.0, 2.5) / 20.0)
        noise *= (0.85 + 0.15 * swell_lin)[:, None]

    # 4. Physical transitions (legato slur continuity, bow-change dip/bite, detached body ring).
    pre_lead_s = 0.0
    if toggles.physical_transitions and toggles.transition_scale > 0.0:
        # Compute instantaneous scalar RMS envelope to reshape onset/offset without altering timbre.
        rms_t = np.linalg.norm(amps, axis=1)
        peak_rms = float(np.max(rms_t)) if len(rms_t) else 0.0

        # 4a. Incoming physical join shaping.
        if trans.kind == "legato_slur" and trans.overlap_s > 0.0 and peak_rms > 1e-8:
            # Center the crossfade across event.onset_s.
            w = min(trans.overlap_s, hold * 0.45)
            pre_lead_s = 0.45 * w
            # Pitch scoop / finger shift glide.
            if abs(trans.scoop_cents) > 0.1:
                tau = 0.026 + 0.00035 * abs(trans.scoop_cents)
                glide = trans.scoop_cents * np.exp(-t / tau)
                f0 = f0 * np.exp2(np.clip(glide, -95.0, 95.0) / 1200.0)
            # Replace slow isolated-note attack ramp with smooth continuous legato handoff.
            # Find steady body reference level around t = min(hold*0.5, max(w*1.6, 0.12)).
            ref_t = min(hold * 0.65, max(w * 1.8, 0.14))
            ref_idx = int(np.clip(round(ref_t / dt), 1, n_t - 1))
            ref_rms = max(float(rms_t[ref_idx]), peak_rms * 0.55)
            join_mask = t <= ref_t
            if np.any(join_mask):
                t_j = t[join_mask]
                # Raised-sine handoff with subtle realistic finger-shift dip near midpoint.
                u_in = np.clip(t_j / max(w, 0.012), 0.0, 1.0)
                handoff = np.sin(0.5 * np.pi * u_in)
                dip_lin = 10.0 ** (-trans.dip_db / 20.0)
                dip_notch = 1.0 - (1.0 - dip_lin) * np.exp(-0.5 * ((u_in - 0.55) / 0.30) ** 2)
                desired = ref_rms * handoff * dip_notch
                # Blend smoothly from desired handoff to original trajectory over [w, ref_t].
                blend_w = _smooth_step((t_j - w) / max(0.02, ref_t - w))
                target_rms = desired * (1.0 - blend_w) + rms_t[join_mask] * blend_w
                ratio = np.where(
                    rms_t[join_mask] > 1e-9, target_rms / np.maximum(rms_t[join_mask], 1e-9), 0.0
                )
                ratio = np.clip(ratio, 0.0, 5.0)
                amps[join_mask] *= ratio[:, None]
                noise[join_mask] *= np.minimum(ratio, 2.2)[:, None]

        elif (
            trans.kind in ("bow_change", "rearticulate")
            and trans.overlap_s > 0.0
            and peak_rms > 1e-8
        ):
            w = min(trans.overlap_s, hold * 0.38)
            pre_lead_s = 0.25 * w
            if abs(trans.scoop_cents) > 0.1:
                f0 = f0 * np.exp2((trans.scoop_cents * np.exp(-t / 0.024)) / 1200.0)
            ref_t = min(hold * 0.6, max(w * 2.0, 0.10))
            ref_idx = int(np.clip(round(ref_t / dt), 1, n_t - 1))
            ref_rms = max(float(rms_t[ref_idx]), peak_rms * 0.55)
            join_mask = t <= ref_t
            if np.any(join_mask):
                t_j = t[join_mask]
                u_in = np.clip(t_j / max(w, 0.012), 0.0, 1.0)
                dip_lin = 10.0 ** (-trans.dip_db / 20.0)
                desired = (
                    ref_rms
                    * (np.sin(0.5 * np.pi * u_in) ** 1.4)
                    * (dip_lin + (1.0 - dip_lin) * u_in)
                )
                blend_w = _smooth_step((t_j - w) / max(0.02, ref_t - w))
                target_rms = desired * (1.0 - blend_w) + rms_t[join_mask] * blend_w
                ratio = np.where(
                    rms_t[join_mask] > 1e-9, target_rms / np.maximum(rms_t[join_mask], 1e-9), 0.0
                )
                ratio = np.clip(ratio, 0.0, 4.5)
                amps[join_mask] *= ratio[:, None]
                noise[join_mask] *= np.minimum(ratio, 2.2)[:, None]
            # Brief bow-reversal harmonic bite (brightens upper partials for ~38 ms).
            if player.family in STRING_NAMES:
                bite_env = np.exp(-t / 0.038) * np.clip(t / 0.008, 0.0, 1.0)
                bite_db = (
                    1.9
                    * toggles.transition_scale
                    * bite_env[:, None]
                    * np.maximum(0.0, log2_h[None, :] - 1.0)
                    / 3.0
                )
                amps *= np.power(10.0, np.clip(bite_db, 0.0, 3.2) / 20.0)

        # 4b. Outgoing physical join shaping (avoid smeared release tails across legato joins!).
        if trans.next_kind == "legato_slur" and trans.next_overlap_s > 0.0:
            # Release cleanly over next_overlap_s starting just before hold.
            w_out = min(trans.next_overlap_s, hold * 0.45)
            t_fade_start = max(0.0, hold - 0.35 * w_out)
            t_fade_end = hold + 0.65 * w_out
            out_mask = t >= t_fade_start
            if np.any(out_mask):
                u_out = np.clip(
                    (t[out_mask] - t_fade_start) / max(0.012, t_fade_end - t_fade_start), 0.0, 1.0
                )
                fade = np.cos(0.5 * np.pi * u_out)
                # Undo original release taper inside [t_fade_start, hold] only where needed, then apply clean fade.
                amps[out_mask] *= fade[:, None]
                noise[out_mask] *= fade[:, None]
            # Trim dead zeros beyond t_fade_end + 1 frame to save synthesis compute.
            keep_end = int(np.searchsorted(t, t_fade_end)) + 2
            if 5 <= keep_end < n_t:
                t = t[:keep_end]
                f0 = f0[:keep_end]
                amps = amps[:keep_end]
                noise = noise[:keep_end]

        elif trans.next_kind in ("bow_change", "rearticulate") and trans.next_overlap_s > 0.0:
            w_out = min(trans.next_overlap_s, hold * 0.35)
            t_fade_start = max(0.0, hold - 0.30 * w_out)
            t_fade_end = hold + 0.70 * w_out
            out_mask = t >= t_fade_start
            if np.any(out_mask):
                u_out = np.clip(
                    (t[out_mask] - t_fade_start) / max(0.012, t_fade_end - t_fade_start), 0.0, 1.0
                )
                fade = np.cos(0.5 * np.pi * u_out) ** 1.4
                amps[out_mask] *= fade[:, None]
                noise[out_mask] *= fade[:, None]
            keep_end = int(np.searchsorted(t, t_fade_end)) + 2
            if 5 <= keep_end < n_t:
                t = t[:keep_end]
                f0 = f0[:keep_end]
                amps = amps[:keep_end]
                noise = noise[:keep_end]

        # 4c. Detached / spiccato natural body ring-out (upper partials damp faster than body resonance).
        if event.articulation == "short" and player.family in STRING_NAMES:
            ring_t = np.maximum(0.0, t - hold * 0.78)
            damp = np.exp(-3.4 * ring_t[:, None] * log2_h[None, :])
            amps *= damp

    # Ensure strictly zero endpoints (zero clicks!).
    amps[0] = 0.0
    amps[-1] = 0.0
    noise[-1] = 0.0
    # Apply player & divisi balance scaling cleanly in control space.
    amps *= event.gain_scale
    noise *= event.gain_scale
    return Envelope(t, f0, amps, noise), pre_lead_s


def _synthesize_envelope(
    env: Envelope,
    sr: int,
    rng_carrier: np.random.Generator,
    rng_noise: np.random.Generator,
    noise_enabled: bool,
) -> np.ndarray:
    """Fast, GIL-friendly vectorized 2D chunked additive + band-noise synthesis."""
    total_s = float(env.time_s[-1])
    n_samples = max(1, round(total_s * sr))
    t_env = env.time_s
    t_end = float(t_env[-1])
    if n_samples <= 1 or t_end <= 0.0:
        return np.zeros(n_samples, dtype=np.float32)

    # Sample-rate instantaneous frequency and modulo-2pi phase accumulation in float64.
    sample_times = np.arange(n_samples, dtype=np.float64) / sr
    f0_s = np.interp(sample_times, t_env, env.f0_hz)
    max_freq = 0.48 * sr
    phase = np.mod(np.cumsum(f0_s) * (2.0 * np.pi / sr), 2.0 * np.pi).astype(np.float32)

    n_harm = env.amplitudes.shape[1]
    offsets = rng_carrier.uniform(-np.pi, np.pi, size=n_harm).astype(np.float32)
    f0_peak = float(np.max(f0_s))
    amp_max = np.max(env.amplitudes, axis=0)
    active_k = [k for k in range(n_harm) if amp_max[k] > 1e-6 and (k + 1) * f0_peak < max_freq]

    # Precompute linear interpolation indices into the 100 Hz control grid once.
    u = np.clip(sample_times / t_end, 0.0, 1.0) * (len(t_env) - 1)
    idx0 = np.minimum(u.astype(np.int32), len(t_env) - 2)
    frac = (u - idx0).astype(np.float32)

    y = np.zeros(n_samples, dtype=np.float32)
    if active_k:
        k_vec = (np.asarray(active_k, dtype=np.float32) + np.float32(1.0))[None, :]
        off_act = offsets[active_k][None, :]
        amps_act = np.ascontiguousarray(env.amplitudes[:, active_k], dtype=np.float32)
        damps_act = np.ascontiguousarray(np.diff(amps_act, axis=0), dtype=np.float32)

        blk = 4096
        for start in range(0, n_samples, blk):
            end = min(n_samples, start + blk)
            p = phase[start:end, None]
            i0 = idx0[start:end]
            fr = frac[start:end, None]
            a_mat = amps_act[i0]
            a_mat += fr * damps_act[i0]
            ang = p * k_vec
            ang += off_act
            np.sin(ang, out=ang)
            ang *= a_mat
            np.sum(ang, axis=1, out=y[start:end])

    if noise_enabled and env.noise_rms.size > 0 and float(np.max(env.noise_rms)) > 1e-7:
        noise_f32 = env.noise_rms.astype(np.float32, copy=False)
        dnoise_f32 = np.diff(noise_f32, axis=0)
        for b_idx, filt in enumerate(filters(sr)):
            col = noise_f32[:, b_idx]
            if filt is None or float(np.max(col)) <= 1e-7:
                continue
            raw = rng_noise.standard_normal(n_samples)
            band = sosfilt(filt, raw)
            std = float(np.std(band))
            if std > 1e-9:
                env_s = col[idx0] + frac * dnoise_f32[idx0, b_idx]
                y += (band * (1.0 / std)).astype(np.float32) * env_s

    return y


def _synthesize_gestures(
    event: ScheduledEvent,
    player: PlayerSpec,
    peak_level: float,
    sr: int,
    config: PerformanceConfig,
) -> tuple[np.ndarray, int]:
    """Generate subtle physical onset/bow/shift/breath gestures on an isolated RNG stream.

    Returns (gesture_audio, lead_samples) where lead_samples >= 0 indicates how many samples
    before event.onset_s the gesture array begins.
    """
    toggles = config.toggles
    if not toggles.gestures or toggles.gesture_scale <= 0.0 or peak_level <= 1e-7:
        return np.empty(0, dtype=np.float32), 0

    g_scale = float(toggles.gesture_scale)
    trans = event.transition
    family = player.family
    filts = _gesture_filters(sr)
    rng = _note_rng(player.player_id, event.event_key, config.seed, "gesture")

    parts: list[tuple[int, np.ndarray]] = []  # (offset_samples_relative_to_onset, signal)

    # 1. Wind / brass soft phrase-entry inhalation breath before onset.
    if (
        trans.breath_before_s > 0.0
        and (family in WIND_NAMES or family in BRASS_NAMES)
        and filts["breath"] is not None
    ):
        dur_s = trans.breath_before_s
        gap_s = 0.028
        n_b = max(16, round(dur_s * sr))
        t_b = np.linspace(0.0, 1.0, n_b, dtype=np.float64)
        contour = (np.sin(np.pi * t_b) ** 1.5) * (0.65 + 0.35 * t_b)
        raw = sosfilt(filts["breath"], rng.standard_normal(n_b))
        std = float(np.std(raw))
        if std > 1e-9:
            # Subtle inhalation (-33 dB below note peak).
            amp = peak_level * 0.022 * g_scale
            sig = (raw / std * contour * amp).astype(np.float32)
            start_rel = -round((dur_s + gap_s) * sr)
            parts.append((start_rel, sig))

    # 2. String bow-settle / bow-change / finger-shift rosin texture.
    if family in STRING_NAMES and trans.bite_level > 0.0 and event.articulation != "pizzicato":
        key = "shift" if trans.kind == "legato_slur" else "rosin"
        filt = filts[key]
        if filt is not None:
            dur_s = 0.032 if trans.kind == "bow_change" else 0.026
            n_g = max(16, round(dur_s * sr))
            u = np.linspace(0.0, 1.0, n_g, dtype=np.float64)
            contour = np.sin(np.pi * np.clip(u / 0.25, 0.0, 0.5)) * np.exp(-3.2 * u) * (1.0 - u)
            raw = sosfilt(filt, rng.standard_normal(n_g))
            std = float(np.std(raw))
            if std > 1e-9:
                # Subtle organic horsehair catch (~ -26 to -31 dB below note peak).
                amp = peak_level * 0.032 * trans.bite_level * g_scale * min(1.4, player.noise_scale)
                sig = (raw / std * contour * amp).astype(np.float32)
                start_rel = -round(0.005 * sr)
                parts.append((start_rel, sig))

    # 3. Wind / brass crisp tongue/embouchure onset chiff.
    if (
        (family in WIND_NAMES or family in BRASS_NAMES)
        and trans.bite_level > 0.0
        and filts["tongue"] is not None
    ):
        dur_s = 0.019
        n_g = max(16, round(dur_s * sr))
        u = np.linspace(0.0, 1.0, n_g, dtype=np.float64)
        contour = np.sin(np.pi * u) * np.exp(-2.6 * u)
        raw = sosfilt(filts["tongue"], rng.standard_normal(n_g))
        std = float(np.std(raw))
        if std > 1e-9:
            amp = peak_level * 0.026 * trans.bite_level * g_scale * min(1.4, player.noise_scale)
            sig = (raw / std * contour * amp).astype(np.float32)
            parts.append((-round(0.003 * sr), sig))

    if not parts:
        return np.empty(0, dtype=np.float32), 0

    min_rel = min(rel for rel, _ in parts)
    max_rel = max(rel + len(sig) for rel, sig in parts)
    lead_samples = max(0, -min_rel)
    total_len = max_rel + lead_samples
    buf = np.zeros(total_len, dtype=np.float32)
    for rel, sig in parts:
        pos = rel + lead_samples
        buf[pos : pos + len(sig)] += sig
    return buf, lead_samples


def render_event_audio(
    event: ScheduledEvent,
    player: PlayerSpec,
    backend: AcousticBackend,
    config: PerformanceConfig,
) -> tuple[int, np.ndarray, VoiceResolution]:
    """Synthesize one dry mono float32 note + transition + gestures at its exact global sample index."""
    sr = config.sample_rate
    # Keep vibrato orthogonal by passing vibrato_cents=0 into Library/Fallback and shaping above.
    lib_player = player.to_library_player(
        detune_cents=player.detune_cents + event.detune_offset_cents,
        vibrato_hz=0.0,
        vibrato_cents=0.0,
        attack_scale=event.attack_scale,
        release_scale=event.release_scale,
    )
    lib_artic = (
        event.articulation
        if event.articulation in ("normal", "legato", "accent", "pizzicato")
        else "normal"
    )
    # The envelope is relative to the attack. This start anchors only the
    # library's motion seed. Absolute time enters at sample placement below.
    lib_note = Note(
        chair=player.player_id,
        pitch=float(event.pitch),
        start_s=event.written_start / PPQ,
        duration_s=float(event.duration_s),
        velocity=int(event.velocity),
        articulation=lib_artic,
        end_velocity=int(event.end_velocity),
    )

    raw_env, resolution = backend.trajectory(lib_note, lib_player, previous=None)
    env, pre_lead_s = _shape_envelope(raw_env, event, player, config)

    rng_carrier = _note_rng(player.player_id, event.event_key, config.seed, "carrier")
    rng_noise = _note_rng(player.player_id, event.event_key, config.seed, "noise")
    tone = _synthesize_envelope(
        env,
        sr,
        rng_carrier,
        rng_noise,
        noise_enabled=player.noise_scale > 0.0,
    )

    onset_idx = round(event.onset_s * sr)
    tone_start = onset_idx - round(pre_lead_s * sr)
    if tone_start < 0:
        tone = tone[-tone_start:]
        tone_start = 0

    peak_level = float(np.max(np.abs(tone))) if len(tone) else 0.0
    gest, gest_lead = _synthesize_gestures(event, player, peak_level, sr, config)
    if len(gest) == 0:
        return tone_start, tone, resolution

    gest_start = onset_idx - gest_lead
    if gest_start < 0:
        gest = gest[-gest_start:]
        gest_start = 0

    lo = min(tone_start, gest_start)
    hi = max(tone_start + len(tone), gest_start + len(gest))
    combined = np.zeros(hi - lo, dtype=np.float32)
    combined[tone_start - lo : tone_start - lo + len(tone)] += tone
    combined[gest_start - lo : gest_start - lo + len(gest)] += gest
    return lo, combined, resolution


@dataclass(frozen=True)
class EventVoice:
    """Actual dry support, including release, and the engine that supplied it."""

    start: int
    end: int
    backend: str
    voice_name: str
    reason: str | None


def render_player_block(
    player: PlayerSpec,
    events: tuple[ScheduledEvent, ...],
    block_start_idx: int,
    block_end_idx: int,
    backend: AcousticBackend,
    config: PerformanceConfig,
) -> tuple[np.ndarray, dict[str, EventVoice]]:
    """Render one exact dry mono float32 block [block_start_idx, block_end_idx) for a single player.

    Bit-for-bit identical to slicing a full-length render at [block_start_idx:block_end_idx].
    """
    sr = config.sample_rate
    block_len = max(0, block_end_idx - block_start_idx)
    buf = np.zeros(block_len, dtype=np.float32)
    resolutions: dict[str, EventVoice] = {}
    if block_len == 0 or not events:
        return buf, resolutions

    t0 = block_start_idx / sr
    t1 = block_end_idx / sr

    for ev in events:
        if ev.support_end_s < t0 or ev.support_start_s > t1:
            continue
        start_idx, audio, res = render_event_audio(ev, player, backend, config)
        end_idx = start_idx + len(audio)
        ov_lo = max(block_start_idx, start_idx)
        ov_hi = min(block_end_idx, end_idx)
        if ov_hi > ov_lo:
            resolutions[ev.event_key] = EventVoice(
                start_idx, end_idx, res.backend, res.voice_name, res.reason
            )
            buf[ov_lo - block_start_idx : ov_hi - block_start_idx] += audio[
                ov_lo - start_idx : ov_hi - start_idx
            ]
    return buf, resolutions
