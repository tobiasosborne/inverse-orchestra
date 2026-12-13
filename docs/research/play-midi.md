# Play a MIDI score with the fitted orchestra

Give the player a Standard MIDI File in **concert pitch**. It follows the
supplied notes, velocities and tempo changes. The fitted profiles change
how the ensemble and recording sound. There is no transcription, score
matching or re-engraving step.

## Try it

Run from the repository root in the project CPU environment. This first
command works in a clean checkout with the test dependencies. It writes
the MIDI and a stereo performance of *The Tern*, an original 18-bar piece
in 6/8. Listen for the oboe passing its melody to the flute at bar 9 and
the change of harmony under the last sustained G.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m scripts.play_midi --example --backend procedural --out outputs/my-tern
```

With the local fitted profiles and instrument banks, play the same file
in two settings, or substitute your own MIDI file.

```bash
python -m scripts.play_midi outputs/my-tern/the-tern.mid --profile amsterdam --out outputs/take-a
python -m scripts.play_midi outputs/my-tern/the-tern.mid --profile dupage --out outputs/take-b
python -m scripts.play_midi my-piece.mid --profile neutral --out outputs/take-c
```

Use a new directory for each take. Open `ensemble.wav` in a stereo player.
Each take includes a machine-readable `receipt.json` and an `events.json`
ledger. Only `--example` writes a MIDI file. The command keeps imported
files in place and retains their SHA-256. It omits free text, track names
and lyrics from the ledger.

The default `library` backend checks the local model hashes before and
after synthesis. It needs the following files according to the parts used.

| Input | Location |
| --- | --- |
| Instrumental desks | `pitched.npz` and `drums.npz` under `runs/colours/bank/` |
| Wordless voice | `runs/cantabile/bank/voice.npz` |
| Amsterdam or DuPage | `runs/visiting/profiles/amsterdam-full.json` or `dupage-full.json` in that directory |

The `neutral` profile is built in. The `procedural` backend uses the
performance engine's analytic approximations for **every** family.
In particular, its percussion and voice are rough stand-ins. It also
accepts the local fitted profiles. Missing assets or wrong digests stop
playback. Family-level fallback with a valid library, for instance on
organ, is reported on the terminal, per note and in the receipt.

## Route desks

This is the project's own orchestral interpretation of selected General
MIDI programs. Full GM emulation is outside its scope. Programs below are
zero-based MIDI bytes. The track index is zero-based, including a conductor
track if present. Channels are numbered 1–16.

Tracks **share program, pedal and controller state** on the same MIDI
port and channel. For example, suppose track 1 selects violin on port 0,
channel 2. If track 4 later selects viola on that same port and channel,
the next attack on track 1 uses viola. A held key retains its original
instrument. A part override fixes the assignment while the controller
and key state remain shared. Each distinct track, port, channel and
section combination gets its own desk.

| Program | Section | Accepted concert MIDI |
| ---: | --- | --- |
| 19 | Organ, Organ bass | 54–108, 21–53 |
| 40 | Violin | 55–105 |
| 41 | Viola | 48–87 |
| 42 | Cello | 36–82 |
| 43 | Double bass | 23–68 |
| 46 | Harp, Harp bass | 48–108, 23–47 |
| 47 | Timpani | 36–60 |
| 52 | Voice | 48–92 |
| 53 | Low voices | 31–60 |
| 56 | Trumpet | 51–87 |
| 57 | Trombone | 28–77 |
| 58 | Tuba | 22–62 |
| 60 | Horn | 34–82 |
| 68 | Oboe | 58–91 |
| 70 | Bassoon | 34–76 |
| 71 | Clarinet | 50–96 |
| 72 | Piccolo | 74–108 |
| 73 | Flute | 59–100 |
| Channel 10, standard kit | Percussion | Bass drum 35/36, snare 38/40, clash cymbals 49/57 |

The two vocal programs follow this project's export convention. Other
exporters may use different registers. The player splits harp and organ
keys automatically, including when explicitly routed to Harp or Organ.
For unassigned tracks, ambiguous string ensembles, alternative voice
registers or a pitched instrument on channel 10, give a case-insensitive
section name from the table. Repeat `--part` as needed.

```bash
python -m scripts.play_midi my-piece.mid --part 2=Viola --part '3:1=Double bass' \
  --profile amsterdam --out outputs/mapped
```

Here all channels on track 2 become viola, and channel 1 on track 3
becomes double bass. A channel override takes precedence over a whole
track override. Unused and duplicate mappings are errors. No octave or
transposition adjustment is applied. Put simultaneous unisons on distinct
channels or ports so each release identifies a unique key.

## What survives the import

- Format 0 and synchronous format 1 use a single clock. Tick deltas
  times microseconds per quarter are accumulated as integers. Division by
  PPQ and one million gives seconds. The initial tempo is 120 quarter notes
  per minute. All tempo changes, leading rests and the last track end count.
  Equal ticks retain track order, then message order within a track.
- A positive-velocity note-on starts a note. Note-off or zero-velocity
  note-on releases the key. CC64 is binary. Values 64–127 defer release
  until the next value in 0–63. There is no half-pedal simulation. The
  ledger records key release and effective gate end separately. Chords
  and pedalled overlaps occupy independent lines.
- CC7 and CC11 multiply as linear faders, each initially 127. Gain is
  `(CC7 / 127) * (CC11 / 127)`. Setup at sample zero is instantaneous.
  Subsequent changes ramp over 120 samples (5 ms). A new command within
  that interval interrupts the ramp at its current level. Only the last
  state at a given sample is applied. Relative level changes survive
  mastering. A uniform change to the whole score can cancel in normalization.
- Track names, time and key signatures, text, nonzero release velocity,
  aftertouch, modulation, pan, reverb and chorus messages are counted as
  ignored. The fitted seating and studio supply panning and ambience. A GM1
  reset before setup, centered pitch wheel, zero bank select and redundant
  All Notes Off after real releases are accepted.
- Unsupported program or percussion assignments, out-of-range keys, a
  conflicting program at one tick across tracks without an override,
  overlapping depressions of the same key, orphan or missing releases,
  fully muted gates, conflicting tempos, SMPTE division, pitch bends and
  other unsupported controls or SysEx fail explicitly. The command checks
  every accepted event has a rendering entry and valid non-silent dry sound.
- This is an in-memory player for files up to 2 MiB, 30,000 attacks,
  900 seconds, 128 overlapping notes per desk and holds up to 90 seconds.
  Each gate must span a sample after rounding. Time and memory grow with
  the score.

Mido reads with `clip=False`. Invalid channel data bytes and pitches
outside the routing table fail. Accepted MIDI keys and onset velocities
are passed through unchanged. The fitted models have a narrower range
of measured **timbres**. Pitched timbre tables use velocity endpoints 44
and 116 with an additional level adjustment beyond them. Drum controls
use velocity 36–116 and timpani resonance ratios use keys 38–57.
Cantabile interpolates body and motion tables across velocity 48–108 and
pitch 31–86. Beyond a table edge the nearest endpoint supplies those
parameters. The requested pitch still sets the fundamental of pitched
voices, subject to tuning and performance gestures.

The [adapter](../../symphony/midi_performance/render.py) schedules gates
directly in seconds with the chamber-orchestra roster. It allows a bow or
breath handoff only at touching instrumental gates. Each wordless line
uses a single rounded vowel and an alto or tenor model. MIDI has no record
of this project's session-specific vowels, special roll rates or plucked
cello instructions. A held timpani key strikes once. For the exact original
performances use their session replayers.

Ledger sample numbers are commanded gate boundaries. A bow change can
begin shortly before a boundary, and a breath, release or ringing drum
can extend outside it. The six [Visiting](visiting.md) buses apply group
gains, spectral tilt, synthetic reflections, decay, recording tone and
stereo width. The profile's tuning applies across the ensemble and the
vocal vibrato settings apply to the learned singer. The command adds four
seconds after the last track end and uses one whole-take gain targeting
stereo RMS 0.074 with sample peak capped at 0.88. It checks the resulting
24 kHz, 24-bit WAV by decoding it. Equal power need not sound equally loud.

For in-memory use, the following returns a stereo float32 array with
shape `(frames, 2)` and the audit dictionary.

```python
from symphony.midi_performance import read_midi, render

music = read_midi("my-piece.mid", parts=["2=Viola"])
wave, audit = render(music, profile="dupage")
assert audit["notes"] == len(music.events)
```

## Local playback checks

The [example](../../symphony/midi_performance/example.py) produced
243 attacks and 36 tempo changes. I adjusted its MIDI faders after
measuring the relative strength of the cello and woodwind groups.
The finalized MIDI SHA-256 is
`ce9970df6c6a86be7e7f7c56e77d7878469b9a817a63c41ecbb807a0b7f02af4`.
The four takes in `outputs/play-midi/the-tern/` have 920,425 stereo
frames apiece and RMS 0.074. Each took 5–6 seconds on one CPU worker.

| Folder | Peak | Side/mid RMS | SHA-256 of ensemble.wav |
| --- | ---: | ---: | --- |
| neutral | 0.553 | 0.528 | `394da8417b29c5949ebc8797724b3dc3bb151af0c2a3b2845a7fba1ab68efd6c` |
| amsterdam | 0.471 | 0.045 | `979f7d1de367ae9af0bfc09dbe4a21338e10ec5fd2f653047f07a44c4f45d552` |
| dupage | 0.580 | 0.616 | `30dfe72b2912f8f6cc94d25d9eda53305de3ca75c10831bdf95da2b34aa1273f` |
| procedural | 0.589 | 0.525 | `6f64b8cdfce418d29cc750e5f8e70abaf39d1260882dc5b42cd334008254e4c7` |

The three library takes share event-ledger SHA-256
`17b93175cc7d11c948df68a8d5572c456b8ebd35b481200ce9994cf55518f0fe`.
The procedural take reports 243 fallbacks. For this demonstration the
neutral library take generated the MIDI, then each other command read the
file. A fresh Amsterdam run starting from `--example` produced identical
MIDI, ledger and WAV bytes. In separate directories with only the 55
runtime source files, the procedural example reproduced exactly. Adding
the two instrumental banks and the Amsterdam profile reproduced the
Amsterdam WAV and ledger exactly. Neither directory contained recordings.
Receipts include core source digests and software versions. Exact bytes
on different numerical libraries or CPUs may vary.

Three other original project files exercised the same importer with the
library backend. Their takes are stored under `outputs/play-midi/`.

| File | Attacks | Seconds with tail | Folders and checks |
| --- | ---: | ---: | --- |
| *Aubade* | 186 | 36.028 | `aubade/amsterdam`, `aubade/dupage`. Piccolo, repeated channel 10 across three ports, 40 modeled drum and cymbal strikes including timpani |
| *A Lantern in the Reeds* | 774 | 72.047 | `lantern/dupage`. 18 desks including 86 sung notes |
| *First Light* | 191 | 52.120 | `first-light/dupage`. Used `--part 4=Voice` because that exported tenor part extends above the Low voices range |

Across the four pieces, all 1,394 positive-velocity attacks and releases
matched Mido's merged playback sequence by key, channel and time, and
all onset velocities matched. The largest time discrepancy was under
5 × 10⁻¹⁴ s. This cross-check uses a second clock calculation on the
same underlying MIDI decoder. It tests note scheduling. It does not
estimate acoustic onset error. No library event used a fallback.
The maximum absolute value across the eight WAVs after a 4× polyphase
upsampling check was 0.666 or less.

Run the [asset-free checks](../../tests/test_play_midi.py) with
`python -m pytest -q tests/test_play_midi.py`. They cover all 21 routing
sections, program changes during held notes, concurrent ports, pedal
overlaps, an unusual 1001 PPQ clock, dynamic controls, invalid inputs,
missing or altered models, fresh outputs and repeatable PCM bytes.

## Scope and credits

The fitted settings are aggregate approximations from the
[Visiting study and its credited recordings](visiting.md#recording-credits-and-use).
That study reports mixed evidence for source specificity. A difference
in stereo width or balance is audible evidence of a setting change.
It cannot establish that the real ensemble or venue was recovered.
All examples are synthetic. No real artist performed these new works.

The instrument models and their source credits are documented in
[The Turning Stair](library.md#source-and-audit-trail),
[Colours](colours.md) and [Cantabile](cantabile.md).
Keep recordings, fitted assets, supplied files and generated
performances local for noncommercial research.
