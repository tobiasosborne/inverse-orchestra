"""Independent full waveform and Fourier audit of the selected local edits."""

import numpy as np
from scipy.fft import rfft

from .loss import Render, Scene, oscillator
from .tone import RATE


def snapshot(y, notes, parameters, players, settings):
    """Rebuild the whole phase-marginal estimate and a realized audio trace."""
    scene = Scene(y, settings)
    for n, state in zip(notes, parameters, strict=True):
        if state is None:
            continue
        i, z = oscillator(n, players[n.chair], state.cents, len(y))
        patches = tuple(view.patch(i, z) for view in scene.spectra)
        waveform = z.real * np.float32(np.cos(state.phase)) + z.imag * np.float32(
            np.sin(state.phase)
        )
        Render(i, waveform, patches, state.gain, state.phase, state.cents).add(scene, 1)
    signed, spectral = scene.total()
    # Also evaluate the exact magnitude spectrum of the *mixed* waveform.
    # This contains phase interactions omitted by the search approximation.
    realized = []
    for view in scene.spectra:
        hop = view.n // 2
        signals = np.lib.stride_tricks.sliding_window_view(np.pad(scene.rendered, hop), view.n)[
            ::hop
        ]
        z = rfft(signals * view.window, axis=-1, workers=1)
        realized.append(float(np.sum((view.target - abs(z).ravel()) ** 2, dtype=float)))
    return scene.rendered, {"signed": signed, "power": spectral, "realized": realized}


def audit(y, notes, study, selected, edits, baseline, updated, price):
    """Bound the promised local improvement by the actual global decrease."""
    expected = sum(study.trials[i].improvement * study.trials[i].energy for i in selected)
    fees = sum(
        price * study.trials[i].energy * (len(edits[i].indices) - len(edits[i].notes))
        for i in selected
    )
    delta = {k: float(np.mean(np.subtract(baseline[k], updated[k]))) for k in baseline}
    w = study.settings.signed_weight
    value = w * delta["signed"] + (1 - w) * delta["power"]
    scale = sum(study.trials[i].energy for i in selected)
    if value + 1e-5 * max(1.0, scale) < expected or value + fees < -1e-5 * max(1.0, scale):
        raise ValueError("Reconstructed objective disagrees with proposed improvement")
    for j in selected:
        a, _ = edits[j].span(notes)
        if round(a * RATE) < len(y) // 2:
            raise ValueError("Attempted to change the earlier passage")
    return {
        "actual": value,
        "fee_change": fees,
        "predicted_minimum": expected,
        "signal_energy": scale,
        "decrease": delta,
    }
