"""Block-streaming concert hall spatializer, early reflections and partitioned OLA reverb."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, rfft
from scipy.signal import butter, lfilter, sosfilt, sosfilt_zi

from .config import PlayerSpec, RoomConfig, canonical_json


def build_hall_ir(room: RoomConfig, sr: int) -> np.ndarray:
    """Synthesize a deterministic, multi-band frequency-dependent concert hall stereo IR."""
    max_rt60 = max(room.rt60_low_s, room.rt60_mid_s, room.rt60_high_s)
    # 1.15 * max_rt60 covers ~69 dB of decay while keeping IR compact (< 4.2 s).
    ir_s = float(np.clip(room.predelay_s + max_rt60 * 1.15, 0.25, 4.2))
    n = max(64, round(ir_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(room.room_seed)
    white = rng.standard_normal((n, 2))

    # Three complementary frequency bands with distinct natural air/wall absorption decay.
    nyq = sr * 0.48
    f_lo = min(460.0, nyq * 0.35)
    f_hi = min(2600.0, nyq * 0.72)

    low_sos = butter(2, f_lo, btype="lowpass", fs=sr, output="sos")
    high_sos = butter(2, f_hi, btype="highpass", fs=sr, output="sos")
    low_noise = sosfilt(low_sos, white, axis=0)
    high_noise = sosfilt(high_sos, white, axis=0)
    mid_noise = white - low_noise - high_noise

    t_eff = np.maximum(0.0, t - room.predelay_s)
    # Smooth onset bloom after pre-delay so late hall wraps warmly around transients.
    bloom = np.clip((t - room.predelay_s) / 0.045, 0.0, 1.0)
    bloom = np.sin(0.5 * np.pi * bloom) ** 2

    ln1000 = 6.907755278982137  # ln(10^3) => -60 dB at t = RT60
    dec_lo = np.exp(-ln1000 * t_eff / max(0.10, room.rt60_low_s))
    dec_mid = np.exp(-ln1000 * t_eff / max(0.10, room.rt60_mid_s))
    dec_hi = np.exp(-ln1000 * t_eff / max(0.08, room.rt60_high_s))

    # Slight warm low-mid dominance typical of shoebox concert halls.
    tail = (
        0.58 * low_noise * dec_lo[:, None]
        + 0.74 * mid_noise * dec_mid[:, None]
        + 0.42 * high_noise * dec_hi[:, None]
    ) * bloom[:, None]

    # Gentle diffuse cross-channel envelopment.
    width = float(np.clip(room.hall_width, 0.0, 1.5))
    mid_sig = 0.5 * (tail[:, 0] + tail[:, 1])
    side_sig = 0.5 * (tail[:, 0] - tail[:, 1]) * min(1.0, width)
    tail[:, 0] = mid_sig + side_sig
    tail[:, 1] = mid_sig - side_sig

    # Gentle top-end hall silk rolloff (~6.8 kHz) to keep diffuse tail velvety.
    if 6800.0 < nyq:
        silk_sos = butter(2, 6800.0, btype="lowpass", fs=sr, output="sos")
        tail = sosfilt(silk_sos, tail, axis=0)

    # Smooth fade-out on final 5% of IR so truncation is completely silent.
    fade_n = max(16, n // 20)
    tail[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None] ** 2

    # Normalize total stereo RMS energy cleanly.
    energy = float(np.sqrt(np.mean(np.sum(tail * tail, axis=0))))
    if energy > 1e-12:
        tail /= energy
    return tail.astype(np.float32)


class StreamingConvolver:
    """Exact stereo Overlap-Add FFT convolution with constant O(L_ir) memory."""

    def __init__(self, ir: np.ndarray, *, sub_block: int = 32768) -> None:
        if ir.ndim != 2 or ir.shape[1] != 2:
            raise ValueError("Expected stereo impulse response of shape (L, 2)")
        self.ir_len = int(ir.shape[0])
        self.sub_block = int(sub_block)
        self.n_fft = 1 << (self.sub_block + self.ir_len - 1).bit_length()
        self._ir_fft = rfft(ir.astype(np.float32), n=self.n_fft, axis=0)
        self._overlap = np.zeros((max(0, self.ir_len - 1), 2), dtype=np.float32)

    def reset(self) -> None:
        self._overlap.fill(0.0)

    def process(self, block: np.ndarray) -> np.ndarray:
        """Convolve an arbitrary-length stereo float32 block, carrying exact tail state."""
        n = int(block.shape[0])
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32)
        out = np.empty((n, 2), dtype=np.float32)
        pos = 0
        ov_len = self.ir_len - 1
        while pos < n:
            take = min(self.sub_block, n - pos)
            seg = block[pos : pos + take]
            conv = irfft(
                rfft(seg, n=self.n_fft, axis=0) * self._ir_fft,
                n=self.n_fft,
                axis=0,
            ).astype(np.float32)
            valid = take + ov_len
            conv_valid = conv[:valid]
            if ov_len > 0:
                add_n = min(ov_len, valid)
                conv_valid[:add_n] += self._overlap[:add_n]
            out[pos : pos + take] = conv_valid[:take]
            if ov_len > 0:
                self._overlap = conv_valid[take:valid].copy()
            pos += take
        return out


@dataclass
class _PlayerSpatialState:
    """Per-player causal filter, ITD, and early reflection carry-over buffers."""

    pan_l: float
    pan_r: float
    dist_gain: float
    wet_send: float
    itd_samples: float  # >0 delays left ear (source on right), <0 delays right ear (source on left)
    lp_b: np.ndarray
    lp_a: np.ndarray
    lp_zi: np.ndarray
    itd_hist: np.ndarray
    er_taps: tuple[tuple[int, float, float], ...]  # (delay_samples, gain_l, gain_r)
    er_hist: np.ndarray


def _early_taps(
    player: PlayerSpec, room: RoomConfig, sr: int
) -> tuple[tuple[int, float, float], ...]:
    """Generate 6 deterministic position-dependent stage early reflections."""
    tag = canonical_json(
        [player.player_id, round(player.stage_x, 3), round(player.stage_y, 3), room.room_seed]
    )
    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)

    x = float(player.stage_x) * min(1.0, room.hall_width)
    y = float(player.stage_y)
    # Physical image-source inspired delays (ms): left wall, right wall, ceiling, rear canopy, cross walls.
    base_ms = (
        14.0 + 7.5 * (1.0 + x) + 3.0 * y,  # left wall
        14.0 + 7.5 * (1.0 - x) + 3.0 * y,  # right wall
        19.0 + 5.0 * y,  # overhead canopy
        27.0 + 11.0 * (1.0 - y),  # rear stage wall
        38.0 + 9.0 * (1.0 - x),  # side-cross A
        49.0 + 9.0 * (1.0 + x),  # side-cross B
    )
    # Opposite-side spatial panning enriches stereo envelopment.
    tap_pans = (-0.78, 0.78, x * 0.25, -x * 0.35, 0.58, -0.58)
    tap_gains = (0.34, 0.34, 0.26, 0.22, 0.17, 0.14)
    taps: list[tuple[int, float, float]] = []
    for ms, t_pan, amp in zip(base_ms, tap_pans, tap_gains, strict=True):
        delay_ms = max(6.0, ms + float(rng.uniform(-2.2, 2.2)))
        delay_samp = max(1, round(delay_ms * sr / 1000.0))
        angle = (float(np.clip(t_pan * min(1.0, room.hall_width), -1.0, 1.0)) + 1.0) * np.pi / 4.0
        sign = 1.0 if rng.random() > 0.35 else -1.0
        taps.append(
            (delay_samp, float(sign * amp * np.cos(angle)), float(sign * amp * np.sin(angle)))
        )
    return tuple(taps)


class StreamingStageMixer:
    """Block-streaming stereo orchestral stage, early reflections, and shared hall reverb."""

    def __init__(
        self,
        players: tuple[PlayerSpec, ...],
        room: RoomConfig,
        sr: int,
        *,
        room_enabled: bool = True,
        master_gain: float = 0.85,
        limiter: bool = False,
    ) -> None:
        self.players = players
        self.room = room
        self.sr = sr
        self.room_enabled = room_enabled
        self.master_gain = float(master_gain)
        self.limiter = limiter

        self._states: dict[str, _PlayerSpatialState] = {}
        self._max_itd = max(4, round(0.0005 * sr) + 2)
        for p in players:
            pan = float(np.clip(p.stage_x * room.hall_width, -0.98, 0.98))
            angle = (pan + 1.0) * np.pi / 4.0
            pan_l = float(np.cos(angle))
            pan_r = float(np.sin(angle))
            dist_gain = float(1.0 / (1.0 + 0.34 * p.stage_y)) if room_enabled else 1.0
            # Deeper players naturally send slightly more energy to the hall than front soloists.
            wet_send = float(0.75 + 0.45 * p.stage_y)
            itd_samples = float(0.00030 * pan * sr) if room_enabled else 0.0

            # Gentle 1-pole distance air-absorption lowpass.
            if room_enabled and room.distance_damping > 0.0 and p.stage_y > 0.05:
                fc = float(
                    np.clip(
                        12200.0 * (1.0 - 0.44 * p.stage_y * room.distance_damping),
                        3400.0,
                        sr * 0.46,
                    )
                )
                alpha = float(np.exp(-2.0 * np.pi * fc / sr))
                lp_b = np.array([1.0 - alpha], dtype=np.float64)
                lp_a = np.array([1.0, -alpha], dtype=np.float64)
            else:
                lp_b = np.array([1.0], dtype=np.float64)
                lp_a = np.array([1.0], dtype=np.float64)

            taps = _early_taps(p, room, sr) if (room_enabled and room.early_level > 0.0) else ()
            max_er = max((d for d, _, _ in taps), default=1)
            self._states[p.player_id] = _PlayerSpatialState(
                pan_l=pan_l,
                pan_r=pan_r,
                dist_gain=dist_gain,
                wet_send=wet_send,
                itd_samples=itd_samples,
                lp_b=lp_b,
                lp_a=lp_a,
                lp_zi=np.zeros(max(len(lp_a), len(lp_b)) - 1, dtype=np.float64),
                itd_hist=np.zeros(self._max_itd, dtype=np.float32),
                er_taps=taps,
                er_hist=np.zeros(max_er, dtype=np.float32),
            )

        # Gentle lowpass on early reflection bus to model wooden stage absorption.
        nyq = sr * 0.48
        if room_enabled and 5200.0 < nyq:
            self._er_sos: np.ndarray | None = butter(
                2, 5200.0, btype="lowpass", fs=sr, output="sos"
            )
            self._er_zi = np.zeros((self._er_sos.shape[0], 2, 2), dtype=np.float64)
            base_zi = sosfilt_zi(self._er_sos) * 0.0
            self._er_zi[:, :, 0] = base_zi
            self._er_zi[:, :, 1] = base_zi
        else:
            self._er_sos = None
            self._er_zi = np.empty((0, 2, 2), dtype=np.float64)

        if room_enabled and room.wet > 0.0:
            ir = build_hall_ir(room, sr)
            self.ir_seconds = float(len(ir) / sr)
            self._convolver: StreamingConvolver | None = StreamingConvolver(ir)
        else:
            self.ir_seconds = 0.0
            self._convolver = None

    def _apply_frac_delay(
        self, x: np.ndarray, delay: float, hist: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact causal fractional delay carrying inter-block state."""
        n = len(x)
        h = len(hist)
        if delay <= 1e-6 or n == 0:
            new_hist = x[-h:].copy() if n >= h else np.concatenate([hist[n:], x])
            return x, new_hist
        combined = np.concatenate([hist, x])
        idx = np.arange(h, h + n, dtype=np.float64) - delay
        i0 = np.floor(idx).astype(np.int64)
        frac = (idx - i0).astype(np.float32)
        delayed = combined[i0] * (1.0 - frac) + combined[i0 + 1] * frac
        new_hist = combined[-h:].copy()
        return delayed.astype(np.float32), new_hist

    def process_block(self, player_blocks: dict[str, np.ndarray], n_samples: int) -> np.ndarray:
        """Spatialize and mix one block of dry mono player stems into stereo float32."""
        if n_samples == 0:
            return np.zeros((0, 2), dtype=np.float32)

        direct = np.zeros((n_samples, 2), dtype=np.float32)
        early = np.zeros((n_samples, 2), dtype=np.float32)
        hall_send = np.zeros((n_samples, 2), dtype=np.float32)

        for p in self.players:
            st = self._states[p.player_id]
            dry = player_blocks.get(p.player_id)
            if dry is None:
                dry = np.zeros(n_samples, dtype=np.float32)

            # Distance air absorption.
            if len(st.lp_zi) > 0:
                filt_y, st.lp_zi = lfilter(st.lp_b, st.lp_a, dry.astype(np.float64), zi=st.lp_zi)
                sig = (filt_y * st.dist_gain).astype(np.float32)
            else:
                sig = dry * st.dist_gain

            # Stereo pan + subtle far-ear ITD.
            if self.room_enabled and abs(st.itd_samples) > 1e-4:
                delayed, st.itd_hist = self._apply_frac_delay(sig, abs(st.itd_samples), st.itd_hist)
                if st.itd_samples > 0:
                    # Source on right: left ear delayed.
                    sig_l = delayed * st.pan_l
                    sig_r = sig * st.pan_r
                else:
                    # Source on left: right ear delayed.
                    sig_l = sig * st.pan_l
                    sig_r = delayed * st.pan_r
            else:
                # Keep history updated in case needed.
                sig_l = sig * st.pan_l
                sig_r = sig * st.pan_r

            direct[:, 0] += sig_l
            direct[:, 1] += sig_r

            # Position-dependent early reflections.
            if self.room_enabled and st.er_taps:
                h_len = len(st.er_hist)
                ext = np.concatenate([st.er_hist, sig])
                for d_samp, gl, gr in st.er_taps:
                    tap_sig = ext[h_len - d_samp : h_len - d_samp + n_samples]
                    early[:, 0] += tap_sig * gl
                    early[:, 1] += tap_sig * gr
                st.er_hist = ext[-h_len:].copy()

            if self._convolver is not None:
                # Feed balanced stereo perspective into shared late concert hall.
                hall_send[:, 0] += sig_l * st.wet_send
                hall_send[:, 1] += sig_r * st.wet_send

        mix = direct
        if self.room_enabled and self.room.early_level > 0.0:
            if self._er_sos is not None:
                er_l, self._er_zi[:, :, 0] = sosfilt(
                    self._er_sos, early[:, 0].astype(np.float64), zi=self._er_zi[:, :, 0]
                )
                er_r, self._er_zi[:, :, 1] = sosfilt(
                    self._er_sos, early[:, 1].astype(np.float64), zi=self._er_zi[:, :, 1]
                )
                early[:, 0] = er_l.astype(np.float32)
                early[:, 1] = er_r.astype(np.float32)
            mix = mix + early * np.float32(self.room.early_level)

        if self._convolver is not None:
            late = self._convolver.process(hall_send)
            mix = mix + late * np.float32(self.room.wet)

        mix *= np.float32(self.master_gain)
        if self.limiter:
            # Gentle transparent soft-knee headroom guard above 0.88.
            mix = (0.94 * np.tanh(mix / 0.94)).astype(np.float32)
        return mix
