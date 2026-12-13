# A sung line over a piano

**The adapted reader reached 82.56% pitch F1 on seven unheard songs
of Schubert’s *Winterreise*.** The original reader reached 42.02% and
a stronger control with pitch smoothing reached 62.04%. All seven
compositions improved over both controls. Recovering note boundaries
remains harder. The new reader scored 68.60% onset F1 at 120 ms and
50.55% at 50 ms. The mean piano-only false alarm rate per song was 8.51%, compared with 5.42% for the original reader. Across all songs combined, the adapted reader marked 1,883 of 21,578 piano-only frames as sung (8.73%).

Both singers, both pianists and both recording conditions appeared in training.
This tests new compositions within a single cycle. These data do not establish transfer to a different soloist, orchestra or choir. The
targets are nominal pitches and timings from semi-automatic score
alignment. A singer can deviate from that alignment, sing through a
release or use vibrato. These scores cannot certify instantaneous F0,
syllables, lyrics or a notated score.

[Split and outcomes](../../benchmarks/lied.md) ·
[Decisions](../../benchmarks/lied-decision.md) ·
[Model hashes](../../benchmarks/lied-decision.json) ·
[First forecast seal](../../benchmarks/lied-forecast.md)

A [later sensitivity study](lied-sensitivity.md) removed exact piano
unisons while retaining all nonsinging frames. Pitch F1 was still
72.72%. Training on one rendition and evaluating the other with no
validation gave 75.64% across the seven songs. Those checks reuse
previously graded material. On orchestral music we found [different
failure modes](aria.md).

## Listen to repeated notes

Run `python -m scripts.lied_listen` after fitting or restoring the
local bank and development set. Open `outputs/lied/village/listen.html`
offline. Use the space bar to play, keys 1–4 to switch readings, and
the overview to seek. The development example is song 17, *Im Dorfe*.
Two readings of the same repeated pitch can contain different attacks.

- In the 1933 performance, listen from about two seconds into the clip.
  The annotation marks four A3 attacks. The adapted reader returns four,
  with the third attack about 0.90 s early. Smoothing merges much of the
  group. In the 2006 performance the first group is a tone lower. The
  adapted reader misses part of the repetition.
- In the two excerpts the original reader proposes 122 and 148 notes,
  the smoothed reader 40 and 45, and the adapted reader 35 and 34.
  Each aligned reference contains 46 notes. Counts alone say little
  about whether the notes agree.
- All playback is [fresh synthesis](../../scripts/lied_listen.py).
  The wordless line uses a harmonic source, vowel resonances and a
  gentle vibrato. The piano uses slightly stretched, decaying partials.
  Activating the piano adds the same **annotation-driven accompaniment**
  to all readings of one performance. Only the listening script uses
  those published piano notes for the backing. The singer reader gets
  waveform samples alone. No recording samples occur in the page.

Two 24-bit mono WAVs per performance give the inferred voice alone and
with piano. The excerpts span 14.0–49.2 s for HU33 and 20.0–59.2 s for
SC06. `HU33.mid` and `SC06.mid` contain the full inferred solo lines of
162 and 148 notes respectively. The MIDI clock represents milliseconds
without imposing a musical meter. Both files passed an event-by-event
readback. A repeat render reproduced the MIDI and WAV files exactly.
Chromium played and switched all four readings on desktop and phone
layouts. There has been no human preference study.

## Read another recording

A portable reader needs the runtime source, `model.json` and three small
NPZ weight files, about 1.4 MB in total. The model manifest and every
weight are checked by SHA-256. No adaptation data or reference loader
is required at playback.

```python
import soundfile as sf
from experiments.lied import Singer

reader = Singer(device="cpu")
audio, sample_rate = sf.read("local/recital.wav", dtype="float32")
result = reader.listen(audio, sample_rate)
for start, release, midi, confidence in result.notes[:8]:
    print(start, release, int(midi), confidence)
```

- Supply finite mono or channels-last floating audio sampled at 8–192
  kHz. The [reader](../../experiments/lied/infer.py) averages the first
  two channels and resamples to 16 kHz. It consumes no filename,
  recording identity, roster, score, key or timing hint. Each recording
  is processed independently.
- `pitch[t]` is nominal concert MIDI or zero at `t / 25` seconds.
  `presence[t]` is the frame posterior for any singing before path
  decoding. The decoder may keep or reject an uncertain frame based on
  neighbors. `notes` is an N × 4 array with onset and release in seconds,
  integral concert MIDI and mean posterior support for that note. These
  scores have no guarantee of probability calibration.
- The output is monophonic. Events never overlap and their half-open
  intervals reproduce the entire decoded pitch track. The decision grid
  covers MIDI 34–88. The training range was much narrower, with two
  baritones. An empty decision has shape 0 × 4.
- The default folder is `runs/lied/bank`. For another verified fit use
  `Singer(folder, digest, device="cuda")` with that fit’s model manifest
  SHA-256. The single-call alternative is `experiments.lied.listen`.
  For a sealed run use `python -m scripts.lied_infer local/recital.wav
  --out runs/lied/recital` from the repository root. Files supplied to
  the sealing tool must be inside that root. The API accepts arrays
  from any source.

On a 44 s development waveform in a separate runtime-only folder, two
CPU threads took 2.44 s and CUDA took 0.66 s. Both produced the same
pitch sequence and 66 notes. Maximum absolute presence difference was
0.00049. Duplicating mono into stereo reproduced every note exactly.
The CUDA pool peaked at 283 MB in this check. The network processes
bounded batches of eight-second windows. Waveform storage, posterior
arrays and decoding backpointers scale with recording duration.

## First held results

Use the [published partition](../../benchmarks/lied.md) and the original
forecasts. Of 24 songs, 13 were used for fitting, four for selection and
seven for testing. Both renditions of a song stay in the same split.
The original [singing study](singing.md) supplied the fixed control and
the starting weights. Recalibration changes its activity threshold.
Smoothing votes for a stable semitone across time and neighboring
pitches. The adapted readers train on real piano and voice together.

All rates below are percentages. Pool the two performances within each
song before averaging the seven song scores. Pitch requires a voiced
frame within 50 cents at the same instant, with no octave forgiveness.
A wrong pitch counts as both a false positive and a missed frame.
Voice measures activity alone. Conditional pitch uses frames where both
sides are voiced. Piano FA is the percentage of annotated piano-only
frames triggering the reader. A smaller FA is better.

| Reader | Pitch F1 | Voice F1 | Conditional pitch | Piano FA | Onset 120 | Onset 50 | With release |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, 0.70 | 42.02 | 84.47 | 49.40 | 5.42 | 31.04 | 18.50 | 11.70 |
| Recalibrated, 0.25 | 43.73 | 90.40 | 48.22 | 13.23 | 29.21 | 17.68 | 11.61 |
| Smoothed | 62.04 | 93.73 | 66.10 | 8.37 | 32.16 | 16.01 | 16.27 |
| Adapted frame winner | 81.84 | 95.39 | 85.74 | 11.12 | 60.64 | 39.10 | 38.08 |
| Path without attacks | 81.05 | 95.07 | 85.19 | 8.56 | 59.69 | 39.92 | 35.08 |
| First model alone | 81.08 | 95.54 | 84.84 | 10.51 | 64.79 | 44.19 | 43.41 |
| Single from scratch | 78.90 | 94.55 | 83.39 | 9.05 | 64.64 | 45.28 | 43.65 |
| Single without CTC | 80.64 | 94.81 | 85.00 | 7.56 | 66.30 | 48.96 | 46.06 |
| Single without piano loss | 81.19 | 94.95 | 85.47 | 7.39 | 67.13 | **50.85** | 46.40 |
| **Adapted ensemble** | **82.56** | 95.25 | 86.65 | 8.51 | **68.60** | 50.55 | **48.00** |

The last three columns use one-to-one maximum-cardinality matching at
exact concert pitch. Onset tolerance is 120 ms or 50 ms. The release
test requires the 120 ms onset plus an offset within the larger of
160 ms and 20% of the reference duration. Repeated notes count
separately. For the four frame readers, the note converter uses a
three-frame median, rounding and a minimum run of two frames.

**What helped?** The adapted frame winner already recovered most of the
pitch gain. Giving the path explicit attack evidence added 8.91 points
of onset F1 and 12.92 points of onset-and-release F1 over the otherwise
identical path. It can start a second event at the same pitch. The three
models together beat the first one on pitch and onset F1. Starting
from existing singing weights helped pitch relative to training from
scratch. The two auxiliary training losses have weaker evidence. Their
removal in separate single-reader fits improved several timing results.
Removing piano supervision also slightly increased pitch F1 over the
matched single model. Preserve the preselected ensemble as primary.

### Results by song

| Song | Voiced frames | Reference notes | Predicted notes | Original pitch | Smoothed pitch | Adapted pitch | Onset 120 | With release |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 03 | 4,543 | 312 | 305 | 40.41 | 62.21 | 85.86 | 69.37 | 49.27 |
| 06 | 7,483 | 412 | 448 | 42.93 | 61.44 | 81.63 | 68.14 | 52.09 |
| 07 | 5,864 | 438 | 420 | 37.65 | 59.52 | 80.38 | 68.53 | 48.72 |
| 11 | 8,358 | 592 | 506 | 44.45 | 65.14 | 81.67 | 64.30 | 40.62 |
| 15 | 3,391 | 194 | 193 | 41.88 | 61.22 | 85.02 | 72.35 | 49.10 |
| 22 | 1,940 | 262 | 184 | 28.41 | 42.74 | 71.36 | 65.02 | 47.09 |
| 23 | 5,120 | 170 | 172 | 58.39 | 82.03 | 92.00 | 72.51 | 49.12 |

Song 22 has the largest proportional note deficit. Song 11 has the
lowest release score and 570 detections on 3,530 piano-only frames.
These are seven paired song comparisons. Do not treat 60,522 frames
as independent test songs.

### Supports and performers

There were 36,699 annotated vocal frames and 21,578 piano-only frames.
The remaining frames also enter the primary score. In the table, hits
are correctly pitched frames, alarms are piano-only false positives,
and matches are the three event tests in the order above. Each method
faced all 2,380 annotated vocal notes.

| Reader | Voiced predictions | Hits | Alarms | Predicted notes | Matches at 120 / 50 / with release |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 29,865 | 14,507 | 1,244 | 5,986 | 1,305 / 774 / 497 |
| Recalibrated | 35,787 | 16,246 | 2,782 | 6,931 | 1,367 / 827 / 542 |
| Smoothed | 36,263 | 23,338 | 1,916 | 2,310 | 747 / 370 / 379 |
| Adapted frames | 38,386 | 30,989 | 2,425 | 1,863 | 1,253 / 788 / 774 |
| Path without attacks | 37,150 | 30,309 | 1,894 | 1,518 | 1,137 / 739 / 659 |
| Single | 38,253 | 30,607 | 2,313 | 2,504 | 1,558 / 1,034 / 1,036 |
| From scratch | 37,036 | 29,305 | 2,023 | 2,250 | 1,453 / 1,010 / 967 |
| Without CTC | 36,379 | 29,645 | 1,649 | 2,062 | 1,438 / 1,041 / 976 |
| Without piano loss | 36,508 | 29,911 | 1,645 | 2,329 | 1,558 / 1,159 / 1,062 |
| Adapted ensemble | 37,196 | 30,723 | 1,883 | 2,228 | 1,563 / 1,128 / 1,092 |

The adapted reader recovered 15,098 of 17,292 vocal frames at annotated
piano unisons, or 87.31%. It recovered 80.51% of the remaining vocal
frames. The original rates were 43.77% and 35.75%. Correct unison pitch
does not identify which source supplied the evidence. Piano-only false
alarms give a separate check on source confusion.

Pooling the whole test partition by rendition gives the following
percentages. Each rendition supplies 1,190 reference notes.

| Performance | Original pitch | Smoothed pitch | Adapted pitch | Adapted onset 120 | With release | Piano FA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HU33 | 45.75 | 69.26 | 84.40 | 71.03 | 51.12 | 9.54 |
| SC06 | 41.11 | 57.99 | 81.79 | 64.60 | 43.62 | 7.95 |

The official [grader](../../scripts/lied_grade.py) stores each recording’s
counts, per-song and per-performance outcomes and the pooled totals in
`outputs/lied/grade.json`. A separate local recount used integer
microsecond comparisons, a framewise active-note matrix and a dense
linear assignment solver. It reproduced every count from all 140
forecasts and all ten macro pitch scores.

## Development and method

Training contains 26 recordings, 5,150 vocal notes and 29,330 piano
notes, spanning about 78 minutes. The eight development recordings
contain 1,074 vocal and 6,234 piano notes. A repeated passage was
inserted by the dataset authors in HU33 song 01 to align its structure.
This song is wholly in the training partition.

The [network](../../experiments/lied/network.py) starts from the original
pitch-time convolutions. Each candidate gets harmonic strength,
contrast, pitch drift, and a time difference of short-window harmonic
energy. Windows of 64, 128 and 256 ms expose different aspects of the
attack and the sustained partials. Residual convolutions also span
thirds, fifths and octaves. Three outputs estimate nominal vocal pitch
including a silence state, attack pitch including a blank state, and
simultaneously active keyboard pitches.

[Training](../../experiments/lied/train.py) samples 8 s passages uniformly
within recordings selected in proportion to length. The same warp
applies to the waveform and the labels. Transposition changes playback
speed as well as pitch. A robust frame loss reduces the influence of
large errors in an approximate alignment. An attack target gives
local timing supervision. Connectionist temporal classification (CTC)
also rewards the order of the attacks without requiring each to fall on
one exact frame. Binary keyboard supervision is auxiliary. At inference
the [decoder](../../experiments/lied/decode.py) only consumes the voice
and attack estimates. It combines log frame support with bonuses for
new attacks in a dynamic program with a minimum dwell of three frames.
That rules out some short notes. Averaging the three models precedes
decoding, and all models see the same audio.

Development macro pitch F1 was 40.51% original, 42.15% after lowering
the threshold, 55.94% with smoothing and 78.07% adapted. Development
informed the architecture, threshold grid, decoder choices and model
selection. In a separate diagnostic we adapted to a single rendition
at a time using only the training songs. Pooled development pitch F1
on HU33 and SC06 respectively was 80.01% and 67.34% after adaptation
on HU33 alone, or 77.46% and 71.63% on SC06 alone. Both renditions
together gave 83.14% and 75.70% for the ensemble. Singer, recording
conditions and amount of data vary together in this diagnostic.
Neither one-rendition model participated in the held comparison.

## Material and release order

Christof Weiß, Frank Zalkow, Vlora Arifi-Müller, Meinard Müller, Hendrik
Vincent Koops, Anja Volk and Harald G. Grohganz published the
[Schubert Winterreise Dataset v2.1](https://zenodo.org/records/10839767)
under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
The [accompanying paper](https://doi.org/10.1145/3429743) describes
the recorded performances. Baritone Gerhard Hüsch and pianist
Hanns-Udo Müller performed HU33 in 1933. Baritone Randall Scarlata
and pianist Jeremy Denk performed SC06 in 2006. The Isabella Stewart
Gardner Museum, Boston, published the latter performance under the
same license. The deposit instructs users against redistributing
modified audio. All recordings remain local. The analysis changes
sample rate, fits new weights and estimates events. The listening
example converts inferred or aligned notes to synthetic sound.

The starting models have separate training sources including
[Cantoría](https://zenodo.org/records/5878677),
[Vocadito](https://zenodo.org/records/5578807) and
[BSED](https://zenodo.org/records/20344500). See the
[original credits and usage conditions](../../benchmarks/singing.md).
Keep this work local and noncommercial. There are no published weight
files, audio excerpts or derived performances in Git.

1. Commit `1b1bb6eb39ffcf04094277569d3254f7129e83f3` fixed the split
   and outcomes. Only requested ZIP byte ranges were fetched. The
   central directory SHA-256, member CRCs and individual file SHA-256
   checks constrain the source bytes. We did not download or recompute
   the digest of the complete archive.
2. Commit `15b56e85c6612c67841f17e085be080098a88d2b` fixed the code,
   models, settings and comparisons before the held waveforms were
   acquired. For test input, a separate process saw only SHA-256
   filenames and the corresponding waveforms. The reader received no work or performer
   metadata. The test release excludes the lyrics and scores.
3. Commit `9c0772972f92843a2000236d8673fd052ef8a2b6` pinned every
   first forecast before retrieval of the held note labels. The
   association with songs and performances was reconstructed only for
   scoring. No model or operating point was changed after testing.

## Reproduction

Use the repository CPU environment, PyTorch, libsndfile, curl and
the original three models and calibration from the [singing study](singing.md).
The inputs are pinned by the original calibration SHA-256. Merely
generating new starting weights on another system need not produce
matching checksums. The following commands assume clean local Lied
folders and the verified starting models. Retain the first run in any
checkout that already contains it.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.lied_data
for name in a b c noctc nopiano cold hu33 sc06
do
  python -m scripts.lied_fit "$name"
done
python -m scripts.lied_bundle --device cpu
bank=$(sha256sum runs/lied/bank/seal.json | cut -d ' ' -f1)
python -m scripts.lied_development "$bank"
model=$(sha256sum runs/lied/bank/model.json | cut -d ' ' -f1)
python -m scripts.lied_listen --digest "$model"
```

Compare `runs/lied/dev/study.json` with the published machine lock.
A fresh training run has its own seals, including a history with elapsed
times. Preserve its model manifest, code and decisions before releasing
any new test audio. The [release tool](../../scripts/lied_release.py)
checks the code against the pinned revision. These commands exercise
the same process with a separately retained local identity.

```bash
revision=15b56e85c6612c67841f17e085be080098a88d2b
lock=runs/lied/dev/study.json
python -m scripts.lied_release audio "$revision" --lock "$lock"
audio=$(sha256sum runs/lied/audio/seal.json | cut -d ' ' -f1)
python -m scripts.lied_release forecast "$audio" --device cuda --lock "$lock"
forecast=$(sha256sum outputs/lied/first/seal.json | cut -d ' ' -f1)
echo "$forecast"
```

Independently retain and verify the forecast seal before obtaining
the test annotations.

```bash
python -m scripts.lied_release annotations "$forecast"
labels=$(sha256sum runs/lied/answers/seal.json | cut -d ' ' -f1)
python -m scripts.lied_grade "$forecast" "$labels"
python -m pytest -q tests/test_lied*.py
```

The first run used Python 3.12.3, PyTorch 2.9.1+cu130 and an RTX 3090.
Each reader has 112,551 parameters. The three main fits selected
epochs 4, 13 and 8 of 26. They took 70.0, 71.3 and 70.8 s including
selection, with a peak reserved CUDA pool of 2.50 GB per fit. Fits ran
one at a time. Forecasting all ten methods on roughly 40 minutes of
held audio and auditing the outputs took 29.93 s. Separate grading
took 5.01 s. The listening script took 51.42 s on CPU.

| First artifact | SHA-256 |
| --- | --- |
| Learning set seal | `5baaa91ed2611c936e344b188d7f416a3fffbb9c012927f8924b6fd631f09e70` |
| Bank seal | `dfeb910934a332b781753856bd40256e687cddbc264cd9c8701128b3a73ddc0f` |
| Model manifest | `c97be7217725451b643f57048612ffdacd4427bf4b6f99e6ba08fb9003b5e030` |
| Development seal | `b6d9daabb8552429ca4dd1620edcda089556828280c166814822425af6cb15b9` |
| Test waveform seal | `ae7f49c68735ae3b2e2b7fee302ae957aa192f8759943d821e01f751277b0c11` |
| Forecast seal | `d04b29d24e7ea82bfc76468fd6c1e68a14796e0c94a47955d6a09d59883333ca` |
| Released annotation seal | `7387e72ba9329e5d0bcb31f0ff551da932a0665ad295bdb067a246255f11d841` |
| Grade | `854d542f9e6a6946871d4e9440142191e244ce47a171b84a198cd569c69d1883` |
| Listening page | `4d53180ef3acb7c5e0a3f38764a2e8e8a1c78d1dc56f561e65f97b28caaf11cd` |
