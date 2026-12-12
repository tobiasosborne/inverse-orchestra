# Night Ferry

*Night Ferry* is an original miniature in 6/8 for eight winds. A rocking clarinet figure and a low bass clarinet open the piece. The oboe introduces the tune. The flugelhorn takes the lead in the middle section before the octet settles on E major. The 24 bars last 46.52 seconds in this rendering.

## What makes the performance a transfer test?

The [calibration manifest](../../benchmarks/winds.md) and [bank fitter](../../scripts/wind_fit.py) were committed at `83b5fdd` before the new score was written. Eight separate performers supplied 419 annotated calibration notes from one chorale, *Du großer Schmerzensmann*. All recordings were made separately. The [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260) material by Stefan Balke, Axel Berndt and Meinard Müller is used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The comparison excerpts are mixed, level matched and resynthesized.

The only musical inputs needed for the new rendition are the frozen 468,141-byte bank and the new concert-pitch MIDI. The performance code supplies a conducting plan and simulated room. The bank contains no PCM, original phrases or sequence of source note events. Replaying in a fresh directory with those two data files and four Python modules produced the same WAV and event log byte for byte.

| Chair | Calibration notes | New attacks | At an unfamiliar pitch | Outside the calibration register |
| --- | ---: | ---: | ---: | ---: |
| Flute | 52 | 74 | 4 | 4 |
| Oboe | 52 | 78 | 14 | 13 |
| Clarinet | 53 | 109 | 15 | 15 |
| Alto saxophone | 52 | 55 | 14 | 14 |
| Flugelhorn | 52 | 51 | 16 | 16 |
| Baritone saxophone | 52 | 48 | 1 | 0 |
| Bass clarinet | 53 | 72 | 6 | 0 |
| Trombone | 53 | 30 | 0 | 0 |
| **Total** | **419** | **517** | **70** | **62** |

An unfamiliar pitch means that this chair did not supply it during calibration. For the 62 attacks beyond a chair's range the oscillator moves to the new pitch and uses the nearest boundary profile. A reference rendition by the eight musicians does not exist here. This establishes replay on new music. It cannot establish how closely the simulated musicians resemble a real ensemble playing it.

## Measured and simulated state

- **From isolated recordings and annotations.** The [fitter](../../experiments/wind.py) measures 40 harmonic levels and six bands of air noise at 19 positions through an attack, sustain and release. A weighted average across nearby notes gives a profile for each observed pitch. The bank also retains estimates of intonation, pitch motion, vibrato, level variation, relative entry delay and timing spread. The timing reference is the median of nearby attacks by five or more distinct players. Recording offsets and room coloration can be confounded with individual habits.
- **From the new score.** The [score generator](../../scripts/night_ferry.py) specifies concert pitches, bar positions, durations, dynamic markings and parts. The engraver's independently generated MIDI and the performance MIDI agree on all 517 note events. Printed slurs and hairpins are editorial. The performance uses explicit dynamics and a shared phrase plan.
- **Simulated behavior.** The [performer](../../experiments/perform.py) draws new oscillator phases, air noise and small deviations using the fitted statistics and a fixed seed. A simple breath-load state increases while playing, decreases through rests and affects entry time, stability, release and level. The conducting plan sets shared tempo and dynamic curves. Virtual seating determines stereo placement and early reflections. A common diffuse tail uses a 1.55 s decay. These are design choices. No physical endurance, psychology, real conductor or shared hall was inferred.

## Reproduce

Use the [research environment](../getting-started.md), including LilyPond. This experiment runs on CPU. It does not need the orchestral checkpoints.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.wind_fit
python -m scripts.night_ferry
python -m scripts.wind_play
python -m scripts.wind_compare
```

Open the results in `outputs/octet/`.

| File | Contents |
| --- | --- |
| `night-ferry.wav` | Stereo 44.1 kHz, 24-bit new performance |
| `night-ferry.pdf` | Two-page concert score |
| `night-ferry.mid` | Eight concert-pitch tracks at the notated tempo |
| `night-ferry.json` | Per-event cue, performed onset, release duration, pitch support and breath load |
| `rehearsal.wav` | First 11 seconds mixed from isolated recordings, one second of silence, then the calibration phrase synthesized from supplied pitch and timing. A single level adjustment per chair and common stereo placement are used. |
| `winds.npz` and `fit.json` | Locally fitted bank and input hashes |

To test a different piece, use a single-tempo MIDI with monophonic concert-pitch tracks named `Flute`, `Oboe`, `Clarinet`, `Alto sax`, `Flugelhorn`, `Baritone sax`, `Bass clarinet` or `Trombone`. A subset is fine. Give each note at least 80 ms. The default *Night Ferry* conducting map is disabled when an external MIDI is supplied.

```bash
python -m scripts.wind_play --midi local/another.mid --out outputs/octet/another.wav
```

The first performance used MIDI SHA-256 `150db56471f58309456df0aa50552375c320ac2fe7836c7e9932456c63864322`. Its WAV SHA-256 was `7bbfc5c223b1046166ef965e604fa8d8f4617fb584025ee2e470259019453c5d`. These identify a particular environment. The isolated replay used `experiments/oboe.py`, `experiments/wind.py`, `experiments/perform.py` and `scripts/wind_play.py` with NumPy, SciPy, SoundFile and Mido.
