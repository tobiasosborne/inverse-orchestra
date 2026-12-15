# Inverse Orchestra

[![Source and tests](https://github.com/tobiasosborne/inverse-orchestra/actions/workflows/ci.yml/badge.svg)](https://github.com/tobiasosborne/inverse-orchestra/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-AGPL--3.0--only-blue)](LICENSE)

**Can we recover a playable score by learning to play a recording back?**

[Project handoff · 13 December 2026](HANDOFF.md) · [Listening guide](docs/field-guide.html) · [Benchmark comparison](docs/research/frontier.md)

Inverse Orchestra is a research project on automatic music transcription and sound synthesis. Its long-term test is Mahler’s Second Symphony, from a concert recording to an engraved conductor’s score and individual parts on a single workstation.

The system proposes notes, assigns them to players and infers written rhythm. It can render competing scores and compare them with the recording in the time and frequency domains. A convincing reconstruction can still put a note on the wrong staff, so we grade the written score separately.

**New to transcription?** Save [From sound to score](docs/field-guide.html)
and open it in a browser. This single-file guide includes playable
examples, an F1 calculator, a glossary and an index of the experiments.
The [listening edition](docs/workbench.md#standalone-listening-guide)
can also embed the local audio comparisons and score pages.

On the [60-recording comparison](docs/research/frontier.md), the strongest
result was orchestral instrument assignment. Across eight Beethoven
excerpts, our section-and-onset F1 at 50 ms was 49.14% against 20.21%
for Dettato and 21.64% for YourMT3+. On the published PHENICX pitch-only
onset test, Dettato led 71.19% to 64.40%. The [synthesis experiments](docs/research/frontier.md#what-synthesis-contributes)
remain separate from the default reader.

## Trainable instruments

This branch builds [a differentiable chain](chain/README.md) from written
notes to the microphone: performer, player, instrument, room and mix as
exchangeable parts. It adapts an instrument model to an unseen player
from 16 seconds of sound. The guide has the baselines and the four
approaches to try next.

## [The road to Mahler II](ROADMAP.md)

**The first playable-movement target is the Andante moderato.**
Two complete study drafts are available on the research workstation.
The [DuPage volume](docs/research/symphony.md) has 288 conductor pages
and 113 player parts. The [Amsterdam volume](docs/research/festival.md)
has 300 conductor pages, 110 parts and 71 minutes of synthesized
playback. Its finale uses a separately preserved recovery after an
interrupted first attempt. DuPage IV also required a retry. The revised
Amsterdam Andante is a separate edition. The [handoff](HANDOFF.md#what-to-open)
lists the local scores, synchronized players and offline guide.

The original Andante readings chose 3/4 where the source uses 3/8.
On a [previously examined 36-measure sample](docs/research/andante-reading.md),
the revised Amsterdam score reached 55.93% exact written F1 after
choosing the shorter unit, borrowing a count from a second performance
and revising rhythm and key signatures. All 67 matches added by the
key change came from one repeated bass figure. In the [Scherzo sample](docs/research/scherzo-print.md)
the first score had zero exact hits. Given the shorter unit, changing
lengths raised the count from 3 to 14 out of 176. Winds and brass
had no exact hits. Neither book is ready for rehearsal.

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
saved before publication. Keep the printed SHA-256 separately. Retry
a failed publication with `python -m symphony publish outputs/my-study
--expect-ledger HASH` to check against that original digest. Without it
the command checks only consistency within the project. The public source tree excludes third-party audio,
trained models and generated editions.

Try [a different written interpretation](docs/workbench.md#compare-an-editorial-alternative)
on the saved hearing. The two versions have separate scores, playbacks
and records of the changes.

```bash
python -m symphony revise outputs/my-study --rhythm phase-lengths --out outputs/my-study/rhythm
```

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

## Find a hidden note in an orchestra

With the same CPU setup, try `make miniature`. It plays an original
32-bar work for 18 staves, then hides the pitch of the first oboe
attack. The [search](scripts/miniature.py) tries all 34 pitches in
the configured range against the stereo mixture, using sample error
and three short-time Fourier resolutions. It writes the score, full
WAV, four listening excerpts and loss table under `outputs/miniature/`.
For engraved PDFs, install the LilyPond wheel listed in `requirements.txt`
and run `python -m scripts.miniature --pdf --out outputs/miniature-print`.

This controlled example supplies the other 773 notes, the part, attack
time and duration. All players are synthesized from the built-in
procedural models. At matched settings, signed, spectral and combined
loss all retrieved the hidden pitch. With a different player seed and
room, spectral loss alone chose an octave higher in our first trial.
One note cannot establish which loss generalizes. The [learned
performances](docs/research/visiting.md) and [full transcription
experiment](docs/research/selfplay.md) use additional local assets.

## What works today

**Listen to a new composition.** In [A Lantern in the Reeds](docs/research/visiting.md),
a wordless alto and chamber orchestra play a 72-second nocturne.
Two sets of 22 controls fitted to the openings of different performances
of *Urlicht* let you exchange the simulated ensemble and recording chain.
The three stereo performances and six stems reproduced byte for byte
without the original concert audio. Swapping the player controls sometimes
improved the fit. There is still little evidence that these parameters
identify the real musicians.

**Check what reached the score.** The following experiments ask
different questions. F1 percentages across rows have different targets
and denominators.

| Test | Observation |
| --- | --- |
| [24 unfamiliar chamber mixtures](docs/research/chamber-transfer.md) | The audio-only reader recovered the exact roster in 17. Section and onset F1 was 85.54%. Exact written span F1 on nominal MIDI bars was 4.55%. |
| [Eight new live ensemble works](docs/research/clock-transfer.md) | Across 21 recordings of eight works the new time-origin rule regressed from 8.19% to 7.17% elapsed pitch-onset F1. Some source files begin with silent counts absent from the recordings. |
| [The same Beethoven music in four performances](docs/research/corroboration.md) | On eight previously examined excerpts, section-aware attack F1 was 55.02% with one recording, 56.14% with two and 57.08% with four. This secondary task supplies the groupings. |
| [A sung solo](docs/research/urlicht.md) | In the Amsterdam recording 114 of 129 expected pitches appeared in order among 138 proposals. The original printed part had zero exact hits. Order ignores time. |
| [Four singing parts](docs/research/choir-read.md) | On the exposed DuPage finale, aligned pitch-set F1 reached 64.70%. Adding vocal part identity reduced it to 39.70%. The time reference here is an aligned MIDI realization. |
| [Predicting a missing piece of waveform](docs/research/phase-fit.md) | Signed waveform error helped rank pitches over short gaps. It did not consistently improve the edited score. |

Use the [listening library](docs/research/study-library.md) to navigate
completed local outputs. The [score desk](docs/research/study-desk.md)
follows an engraved part with synthesized playback. [Follow both concerts](docs/research/count-disputes.md)
compares paired passages from all five movements and shows where the
two clocks disagree. The [paired desk](docs/research/duo-desk.md)
switches between two real *Andante* performances, and the [vocal desk](docs/research/voice-desk.md)
lets you isolate the synthetic singer. The public checkout contains
the builders, and all recordings and generated scores stay local.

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

**Give the orchestra a new score.** The [MIDI player](docs/research/play-midi.md)
accepts concert-pitch files for the supported orchestral instruments.
With the local banks and profiles you can try your own piece through
either set of fitted controls. The original miniature *The Tern* also
plays on a CPU with no downloaded instruments.

We also [transcribed four performances of *The Tern*](docs/research/tern.md)
from their sound alone. Synthetic teaching helped with the harp and
hurt several other sections. Both readers recovered 18 measures
but chose the right meter in only one of four renderings.

```bash
python -m scripts.play_midi --example --backend procedural --out outputs/my-tern
python -m scripts.play_midi my-piece.mid --profile amsterdam --out outputs/my-performance
```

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
