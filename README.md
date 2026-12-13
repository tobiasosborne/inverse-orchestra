# Inverse Orchestra

[![Source and tests](https://github.com/tobiasosborne/inverse-orchestra/actions/workflows/ci.yml/badge.svg)](https://github.com/tobiasosborne/inverse-orchestra/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-AGPL--3.0--only-blue)](LICENSE)

**Can we recover a playable score by learning to play a recording back?**

Inverse Orchestra is a research project on automatic music transcription and sound synthesis. Its long-term test is Mahler’s Second Symphony, from a concert recording to an engraved conductor’s score and individual parts on a single workstation.

The system proposes notes, assigns them to players and infers written rhythm. It can render competing scores and compare them with the recording in the time and frequency domains. A convincing reconstruction can still put a note on the wrong staff, so we grade the written score separately.

## [The road to Mahler II](ROADMAP.md)

**Our first target is a playable edition of Movement II, Andante moderato.** The [first integrated study edition](docs/research/symphony.md) covers all five movements, with 288 conductor pages, 113 individual parts and 84 minutes of synthesized playback. Movement II still fails the strict score check on the verified sample. The reader chose 3/4 where the source uses 3/8.

[Milestones and success criteria](ROADMAP.md#milestones) · [Next experiments](docs/roadmap.md) · [Getting started](docs/getting-started.md) · [Architecture](docs/architecture.md) · [Evaluation](docs/evaluation.md) · [Experiment reports](docs/research/README.md)

## Transcribe a recording

With the [local models and tools](docs/workbench.md) installed, use
one command to check the setup and another to create an edition.

```bash
python -m symphony doctor
python -m symphony transcribe recording.wav --out outputs/my-study
```

Open `outputs/my-study/study/desk/index.html` to follow the conductor
score, hear the readback and inspect the parts. Use `--profile chamber`
for a small ensemble. A list of players is optional. The first ledger is
saved and hashed before publication, so `python -m symphony publish
outputs/my-study` can retry a failed publication without another
transcription. The public source tree excludes third-party audio,
trained models and generated editions.

## Try a one-note experiment

On Ubuntu with Python 3.12, Git, Make and a C++17 compiler, run the following from the repository root. This CPU demo needs no recordings, sound banks or neural checkpoints.

```bash
sudo apt-get install g++ make libfftw3-dev libfluidsynth3 python3-venv
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements-test.txt
make demo
make check
```

The [demo](scripts/demo.py) generates a 440 Hz tone. Two candidate scores disagree by an octave. The initial prior favors A3. The waveform comparison selects A4. Listen to the target and fitted WAVs in `outputs/demo/` and open the resulting MusicXML or MIDI. This controlled test exercises one decision inside the score search.

For a real recording, follow the [installation and transcription guide](docs/getting-started.md). The string and wind pipelines can also take an unordered list of players.

## What works today

- **[First chamber transfer](docs/research/chamber-transfer.md).** Across 24 unfamiliar recordings of 17 works, [one audio-only command](docs/research/chamber.md) found the correct instrument list on 17 recordings. It reached 85.54% section-aware attack F1 and 4.55% exact written F1 against nominal MIDI bars. Wrong meter and time scale invalidated many notes. The roster-assisted unison reader reached 91.90% and 5.31%, respectively.
- **[Score study desk](docs/research/study-desk.md).** Follow the 288 printed Mahler pages with synthesized playback, loop a measure and open individual player parts. [Studio calibration](docs/research/acoustics.md) can apply a measured profile to another score. Different room settings can give equally good comparisons.

- **Chamber music.** The current specialist decoders produce printable scores, parts, MusicXML, MIDI and decision records. The [wind experiments](docs/research/wind.md) and [string experiments](docs/research/strings.md) document where the methods needed revision.
- **New quartet works.** The [clock and voice study](docs/research/quartet-clock.md) increased exact written-note F1 from 5.02% to 24.05% on 82 clips from eight previously unused works. No complete score was correct.
- **Violin and piano.** On [eight held-out excerpts in three acoustic conditions](docs/research/duet.md), the combined detector reached 91.52% player-aware onset F1 and recovered both players in 177 of 348 unison comparisons. Meter errors left only 2.80% exact written-note F1.
- **Earlier pilot.** On the first Mozart excerpt the frozen model recovered all 99 attacks by pitch, player, elapsed musical position and duration. Incorrect meter left only 20 correct written events. On the other two excerpts it scored zero exact written events. All three passed the structural test *after* development against those examples.
- **Orchestral music.** An early system rendered all five Mahler movements. Its separate [Beethoven benchmark](docs/research/mahler.md) reached 11.3% written-note F1. The Mahler score is an experimental draft. A [stricter score audit](docs/research/beethoven-written.md) also checks absolute bars and individual desks.

## Where the work lives

| Directory | Responsibility |
| --- | --- |
| [symphony](symphony/) | Typed score, concert and transposed editions, expressive markings and orchestral playback |
| [orchestra](orchestra/) | Acoustic evidence, instruments, pulse, score representation and orchestral baseline |
| [strings](strings/) | Individual string players, crossing voices, timbre and harmonic reconstruction |
| [edition](edition/) | Written rhythm, spelling, transposition, engraving and round-trip checks |
| [inverse](inverse/) | Instrument profiles, oscillators, room and mixing experiments |
| [joint](joint/) | Discrete score edits, performance inference and native waveform scoring |
| [experiments](experiments/) | Synthetic training, calibration, transfer tests and ablations |
| [benchmarks](benchmarks/) · [scripts](scripts/) · [tests](tests/) | Input manifests, independent graders, reproduction commands and regression tests |

## Build the orchestra

[The Turning Stair](docs/research/library.md) uses a bank of twelve orchestral instruments plus four plucked string variants learned from isolated notes. Play a new miniature with moving or still players, audition individual chairs, or replace a single violinist. The same models expose harmonic profiles to the transcriber.

Run `make players` for the [eight-player experiment](docs/player-library.md). Estimate the brightness of one violin from a solo, then listen to the change in the ensemble. The notes and the other players stay fixed.

On [eleven previously unseen quartet movements](docs/research/adaptation.md), recording-specific profiles predicted harmonic levels more accurately. They failed to improve written staff assignment. See the [adaptation experiment](docs/roadmap.md#2-test-adaptation-on-unheard-music).

Try the [oboe listening test](docs/research/oboe.md) to hear how a player learned on other music compares with fitting individual harmonics to the performance. The same CPU experiment holds out pitches, dynamics, registers and key signatures.

[Night Ferry](docs/research/night-ferry.md) takes the next step. Freeze eight wind models learned from one chorale and have them play an original score in a simulated hall. The new performance can be rendered with the fitted parameters and MIDI alone.

The [violin and piano arrangement](docs/research/duet.md#from-one-mixed-recording-to-a-new-duet) learns the two player profiles from a single mixed WAV after automatic separation and transcription. It uses no source audio at playback.

[The violin follow-up](docs/research/bow.md) compares that first player with a neural instrument trained on individual bow strokes. The piano, hall and note timings stay fixed.

[Between two notes](docs/research/transitions.md) isolates the short transition between violin notes. Listen to the same performance with three different ways of joining the notes, or render your own duet.

The [Bach transfer study](docs/research/phrase.md) tests how much the bow changes should vary. The offline player lets you hear three performances of the same duet and inspect the six engraved scores the transcriber recovered from their audio.

Try the [violin and piano reader](docs/research/duet-cross.md) on your own WAV. Its written rhythm and its performance MIDI can use different evidence for note length. The [piano experiment](docs/research/hammer.md) asks whether practice on generated exercises improves detection on real recordings.

## Contributing and license

Read [CONTRIBUTING.md](CONTRIBUTING.md) before publishing experiments. Original project code is licensed under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`). Recordings, source scores, pretrained weights, sound banks and fonts stay outside Git. See [external resources](docs/resources.md) for attribution and acquisition.
