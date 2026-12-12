# Does one audio measurement improve a fitted piano detector?

On the [first piano panel](hammer-transfer.md) synthetic pretraining failed to transfer. Adjusting the expected frequencies by the recording's tuning helped in an exploratory intervention. This next test uses **fresh works** to compare adjusted, fixed and oppositely adjusted frequencies. It does not retest the first panel's claim about pretraining.

Use the same [MusicNet catalogue](https://zenodo.org/records/5120004), mirror, 40-second prefix, exact pitch, one-to-one onset matching at 100 ms and balanced work averaging. Exclude every catalogue number in the first panel. Schubert has no remaining eligible works. Order Solo Piano recordings at least 40 seconds long by SHA-256 of `hammer-2/<id>` and take the first ten distinct catalogue numbers each for Bach and Beethoven.

- Bach, 2196 2302 2304 2248 2300 2228 2240 2215 2200 2213
- Beethoven, 2564 2390 2532 2357 2678 2575 2528 2618 2325 2556

Lock audio and models before inference. Seal all predictions before fetching CSVs. Never drop failed estimates. Count them as empty. Keep the same thresholds and detectors. The musician or source collection may overlap the first panel. The project's fitted small detectors have not trained on these works.

**Primary contrast.** For the synthetic-initialized phase detector trained on all eight KRAISLER examples, adjust its assumed partial frequencies by the measured tuning minus the median of the 24 training mixes. Use Dettato's audio-only tuning estimate directly, including values within ten cents of A440. The waveform and times stay unchanged. Compare to the same detector without adjustment. Average seed F1 within each work, then works equally. A positive result requires the paired 95% work bootstrap interval to be above zero (20,000 draws, seed 6251). Report losses by composer. Secondary checks use the opposite shift, the equal-update real-only detectors, the low-data condition and the original synthetic-only detectors. Do not select different corrections per work.
