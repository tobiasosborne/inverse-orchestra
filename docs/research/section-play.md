# The sound of a section

The [orchestral renderer](../../symphony/performance/engine.py) can play every desk of a recovered [score](../../symphony/score.py) with new oscillators. Give it a note ledger, a compiled [instrument bank](library.md), and a choice of players and room. It needs no concert audio at playback. A pleasing rendering does not establish that the written notes are correct.

## Two readings

- **Readback** schedules pitches from the bar grid, written durations and inferred tempo map. It can use the estimated velocities and add phrase motion. It ignores recorded note onsets, key releases, confidence scores and raw observation IDs. The clock and dynamics are still estimates from the recording.
- **Performance** keeps the estimated onset and release of each selected note. This lets a listener judge the effect of quantization. Neither mode plays a rejected observation.

The [tests](../../tests/test_section_play.py) perturb the source times and add unused events. Readback is unchanged. The two clocks are useful for distinguishing a mistake in note detection from a mistake in deciding what to print.

## How to listen

Use the [research environment](../getting-started.md) and [bank fit](library.md). Replace `local/ledger.json` with an inferred score. For an asset-free audition use `--fallback-only`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.section_play audition --bank runs/library/bank.npz --workers 6 --out outputs/section-play/ensemble
python -m scripts.section_play render local/ledger.json --mode readback --bank runs/library/bank.npz --normalize-peak .89 --workers 6 -o outputs/heard-score
python -m scripts.section_play render local/ledger.json --mode performance --bank runs/library/bank.npz --normalize-peak .89 --workers 6 -o outputs/heard-attacks
python -m scripts.section_play window local/ledger.json --start 19 --end 25 --cache-dir runs/section-play/edit -o outputs/heard-clip
```

The example writes `mix.wav` and `manifest.json`. Use `--stream-only` for a long performance with limited RAM. Peak normalization needs the buffered path. For a controlled experiment use one common gain across versions. A `--config-json` file for a render or window can specify room settings, desk sizes, the conductor's phrase curves and individual players. The optional block cache belongs in an ignored directory. Use the same directory to hear a nearby edit without recalculating the entire orchestra.

## What is measured and what is simulated

The [bank](../../experiments/library/play.py) supplies measured pitch and dynamic responses, a noise model, and a short trajectory of partial amplitudes. The [roster](../../symphony/performance/roster.py) assigns each musician a reproducible tuning, vibrato, tone and timing variation. The default string section has six players for each violin desk, four each for viola and cello, and three basses. Changing the seating changes the stereo image while preserving dry strokes. The estimated desk identity and the simulated number of players are separate.

The [planner](../../symphony/performance/planner.py) divides simultaneous lines among players and chooses attacks and transitions from note gaps, intervals and detached markings. The [synthesizer](../../symphony/performance/synth.py) blends connected notes and models shifts, bow changes, breaths and tongue noise. The [hall](../../symphony/performance/room.py) applies spatial delays, panning, early reflections and frequency-dependent late reverberation. These are performance hypotheses. We have no measurements establishing the original seating, specific bow direction, player count or hall response.

The [fallback](../../symphony/performance/fallback.py) covers unavailable instruments, including voice, organ, timpani, harp and unpitched percussion. Every rendering lists the affected chairs. Voice playback is a pitched approximation without words. `--strict-library` rejects missing voices. The engine can also run entirely without fitted parameters for tests.

## Original control and scale

*Arioso e Scherzino* is an original 24-bar miniature with 415 notes on 14 chairs. The first audition used 32 players and the development bank (SHA-256 `d581765653f0796e62c36ad613be7dd6e095ba39c39aabd1bf3a5904c499d15a`). The 60.3-second readback took 12.48 seconds on six CPU workers. Reseating the players reused all 192 dry blocks. A separately rendered six-second window agreed sample for sample with the same region of the full output. The matched controls include one player per desk, no transitions or humanization, dry playback, alternate seating and entirely analytic instruments.

A longer synthetic test contained 268 bars and 9,723 individual player notes. A cold streaming render of 636.4 seconds took 82.08 seconds. A room edit took 20.79 seconds with all 1,728 blocks cached. A single violin-note change reused 1,722 blocks. These timings describe one workstation and the first sparse cache format. They exclude fitting. The reported process RSS excludes separate worker processes.

The current [cache](../../symphony/performance/cache.py) records a payload check bound to each dry block's key. Only the player's scheduled local events, synthesis parameters, backend and configuration affect this identity. A silent block occupies 32 bytes including its integrity tag. Cleanup recognizes only the current cache's own files. Page rendering and audio rendering use separate caches.

## First full Movement II playback

On the first joint score of the DuPage recording, the 21 inferred chairs expanded to 42 players. Nineteen chairs used the fitted bank. Timpani and a suspected voice used the analytic fallback. The latter is an example of a possible instrument-assignment error. The first readback lasted 622.37 seconds and took 83.17 seconds on six CPU workers. A second cold render on four workers reproduced the normalized 24-bit stereo WAV byte for byte. This is a research draft with a known meter error. The timing and pitch checks are separate from the ability to synthesize its notes.

| File | SHA-256 |
| --- | --- |
| Readback WAV | `4d203ef9b2cbb690c9903bdeadef9b961f842950b5d8e3f32ef2cce28715784f` |
| Performance WAV | `140281e141f5bd54a0cf6ca00ceb09beba042da92618ff16e9bc0578db78eaeb` |

## Rendering the same decision twice

The measurements above describe the original player at `0dba289`. Version 2
uses the player's identity and written onset to seed its motion. Moving a clock
anchor by 0.4 microseconds no longer draws a new bow stroke. Every synthesis
control in the cache key keeps its full precision. The new dry block format
stores each sounding event's actual backend and sample bounds under the same
integrity check as its samples. A single player can use the library for one
note and a fallback for another. Both sources appear in the report, including
when every block was cached.

The manifest counts dry events that intersect the requested samples. Later
reverberation can still be audible in a window with no dry events. The block
overlap includes the longest release in the loaded bank. The configured
`tail_seconds` remains a limit on the complete output after the last note.
The score digest matches the exact saved ledger. The mix digest covers the
interleaved float32 samples, including normalization when requested. A
separate file hash covers the WAV header. The seven-way audition still
applies a single listening gain to its separate 24-bit copies.

Use a new output directory for each render. Python returns the mix alone by
default. Request `return_chair_stems=True` to retain every desk in memory, or
`write_chair_stems=True` with an output path to stream the desks to disk.
For a completely streamed render set `return_audio=False` and `write_wav=True`.
The audition and benchmark have fixed protocols. Use the render and window
commands for custom configurations. A benchmark with prior cache hits reports
its first pass as `initial_full_stream`.
