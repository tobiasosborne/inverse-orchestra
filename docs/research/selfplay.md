# Can an orchestra teach a listener another piece?

**The adapted reader improved mean section F1 from 46.81% to 48.36%
on two synthetic performances of one new score.** It made more precise
predictions but found fewer correct attacks in both rooms. In the
Near room F1 rose from 47.67% to 53.15%. In the Far room it fell from
45.95% to 43.56%. Simply changing instrument names on the original
inventory lowered the mean to 43.02%.

The clearest positive result is the harp. The adapted reader recovered
57 of 250 harp commands across the two takes, where the original
found none. Some formerly reliable winds, lower strings and doubled
lines suffered. Keep the existing concert defaults.

[Prior protocol](../../benchmarks/selfplay.md) ·
[Decisions and model hashes](../../benchmarks/selfplay-decision.md) ·
[First forecasts](../../benchmarks/selfplay-first.md)

## Listen to what came back

Open `outputs/selfplay/audition/listen.html` offline in a browser with
Web Audio and FLAC support. Press space to play. Keys 1–4 switch between
the input, frozen reading, reassignment and adaptation on one clock.
Choose Near or Far to change which recording supplied the evidence.

| Try | What to listen for |
| --- | --- |
| Horn and harp | The original score opens with a horn call and plucked notes. Listen for changes to the instruments carrying them. |
| Alto entrance | The wordless line appears in both readers. Follow the notes outlined on the voice row. |
| In motion | Short instrumental replies can disappear when two desks share a note. |
| Brass and strings | Compare the fullness of the original score and the sparser selection returned by the adapted reader. |

The outlines show the command ledger, exposed here only after grading.
Green marks a correct pitch, onset and section. Among the remaining
notes, yellow identifies a pitch and time matched to a different
section. Red marks remaining predictions. The seven display rows group
related instruments. Matching still requires the exact section.

The [audition](../../scripts/selfplay_listen.py) includes the two fresh
synthetic inputs. The three readings of each are performed anew with
the same oscillator banks, neutral room, fixed velocity 76 and a
single rounded vowel. A change to the selected room changes the
reader's input. The playback room for recovered notes stays neutral.
The audition omits original expression and tempo metadata. All eight
streams are matched in average power. Six 24-bit stereo WAVs and six
MIDI files sit alongside the page. A millisecond MIDI clock preserves
performance events without implying recovery of meter or barlines.
Simultaneous note lanes in the MIDI exports keep overlapping attacks
separate. They do not identify individual players.

## What was held out

The listener’s author wrote [A Lantern in the Reeds](visiting.md) and
had previously rendered it. The composition was familiar to the
developer. The adaptation models saw no examples from this work.
This is **synthetic development**, with a fresh seed and a common
rendering engine for teaching and evaluation. No live performance or
historical recording profile enters the new experiment. No claim
about generalization to real concerts follows from these numbers.

The [teaching generator](../../experiments/selfplay/music.py) uses
four separately composed audition pieces, including the original
*Calls*, [The Turning Stair](library.md), [Aubade in D minor](colours.md)
and [Still Water, First Light](cantabile.md). Four arrangements per
work give 16 dry performances. The native and alternate versions
change playable orchestration, pitch register, timing scale and
player seed. For development, use only *Crossing Light* and *Copper*,
a new 5/8 exercise with soloist and harp. The two rooms yield 32
teaching and four development recordings.

A first development trial missed an oboe doubling the violin in
*Copper*. This motivated [eight additional teaching arrangements](../../experiments/selfplay/doubles.py)
of the original four themes. Both room versions of each contributed
to the `doubled` control only. Keep the primary result separate from
that development-informed control.

| Split | Takes | Command attacks | Pooled acoustic proposals |
| --- | ---: | ---: | ---: |
| Main teaching | 32 | 5,376 | 5,877 |
| Additional unisons | 16 | 4,376 | 2,918 |
| Development | 4 | 1,430 | 1,654 |

Each pair shares one dry performance. The Near studio has 1.05 s
midband decay and late gain 0.21. Far uses 2.65 s and 0.85. The
stereo side multipliers are 1.20 and 0.53. Bass and treble filters
also differ as specified in the protocol. All were set by hand.
The experiment cannot isolate the effect of reverberation from
bandwidth or stereo differences. Nor are these two independent
examples of new music.

## From waveform to assignments

1. The frozen [single-recording listener](../../experiments/selfplay/front.py)
   takes five acoustic views of the same take, including its channels
   and two playback speeds. It returns pooled attack candidates with
   estimated starts, releases, pitches and section support. The
   frequencies, durations and velocities of the original score never
   enter the listener. It receives no companion recording.
2. On the teaching set only, match each simultaneous pitch group to at
   most one proposal within 100 ms. A true unison can support several
   binary section targets. Neighboring repeated notes cannot create
   that label merely by falling within tolerance of a proposal.
3. [Local measurements](../../experiments/selfplay/acoustic.py)
   describe changes in channel balance and complex cross-power near
   harmonic arrivals. For each candidate pitch, compare its harmonic
   profile to [templates](../../experiments/selfplay/palette.py)
   compiled from the shared synthetic banks across the available
   instrument vocabulary. Inputs also include detector strengths,
   estimated hold length, pitch and section evidence. No absolute
   recording position is a learned feature.
4. The primary [calibration](../../experiments/selfplay/train.py)
   averages three small neural classifiers with 99,711 trainable
   parameters in total. Each gives independent probabilities for
   21 sections. Use the existing instrument ranges and 67 ms
   same-key suppression per section. The 24 kHz mixes follow the
   original detector’s sample-rate rule for unpitched percussion.
   All accepted pitches and times come from acoustic proposals.
5. The [reassignment control](../../experiments/selfplay/head.py)
   keeps every original pitch, start, release and multiplicity.
   At each proposal it substitutes the same number of distinct
   highest-ranked playable sections. This confirms that a gain from
   changing which proposals survive can coexist with worse assignment
   on a fixed inventory.

The original and adapted development means were 44.00% and 60.88%.
Recalibrating the old threshold alone gave 44.06%. New numeric
calibration without the direct waveform features gave 57.01%,
stereo cues plus detector features 60.22% and the denser teaching
control 58.75%. Those development gains did not persist at the
same size on the reserved work.

## First results

Each performance has 774 reference commands. Use exact concert MIDI
pitch and section with one-to-one onset matching at 100 ms. Section
groups include both violin desks under violin, for example. A pair
of desks still contributes two reference events at a unison. Report
percentages, averaging the two performance scores equally. Strict
requires a 50 ms onset. Pitch ignores section while retaining
one-to-one matching. Hold requires a 100 ms section match and a
release within 50 ms or 20% of the reference duration, whichever
is greater. The [grader](../../scripts/selfplay_grade.py) stores per-section counts
for each reading in `outputs/selfplay/grade.json`.

| Reading | Near F1 | Far F1 | Mean F1 | Strict | Pitch | Hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen single | 47.67 | 45.95 | 46.81 | 46.81 | 63.54 | 34.09 |
| Adjust cutoff only | 46.87 | 44.72 | 45.79 | 45.73 | 62.31 | 33.04 |
| Detector features only | 44.89 | 39.21 | 42.05 | 42.05 | 67.18 | 32.81 |
| Without new stereo cues | 47.03 | 40.78 | 43.90 | 43.90 | 68.93 | 34.00 |
| Without templates | 50.49 | 41.59 | 46.04 | 46.04 | 68.50 | 35.90 |
| Extra pitch motion | 51.50 | 41.85 | 46.68 | 46.68 | 68.42 | 36.49 |
| Fixed-inventory reassignment | 45.90 | 40.13 | 43.02 | 43.02 | 63.54 | 32.86 |
| Denser teaching | 51.30 | 43.60 | 47.45 | 47.45 | 64.56 | 37.17 |
| Near-trained | 48.34 | 32.08 | 40.21 | 40.21 | 67.13 | 31.19 |
| Far-trained | 52.58 | 44.33 | 48.46 | 48.46 | 68.33 | 37.74 |
| **Both rooms, primary** | **53.15** | **43.56** | **48.36** | **48.36** | **66.03** | **38.18** |
| Matched, grading only | 48.34 | 44.33 | 46.34 | 46.34 | 68.49 | 36.30 |
| Mismatched, grading only | 52.58 | 32.08 | 42.33 | 42.33 | 66.97 | 32.63 |

The Far-trained model narrowly exceeded the preselected primary mean.
It beat the Near-trained model in **both** rooms. That helps explain
why matching the room looks useful on average but fails in the Near
room. The matched and mismatched rows merely rearrange already sealed
results. No listener knew which room it heard.

### What the F1 gain costs

| Reading | Near predicted / correct | Precision / recall | Far predicted / correct | Precision / recall |
| --- | ---: | ---: | ---: | ---: |
| Frozen single | 812 / 378 | 46.55 / 48.84 | 771 / 355 | 46.04 / 45.87 |
| Adjust cutoff only | 997 / 415 | 41.62 / 53.62 | 939 / 383 | 40.79 / 49.48 |
| Detector features only | 585 / 305 | 52.14 / 39.41 | 445 / 239 | 53.71 / 30.88 |
| Without new stereo cues | 659 / 337 | 51.14 / 43.54 | 516 / 263 | 50.97 / 33.98 |
| Without templates | 652 / 360 | 55.21 / 46.51 | 563 / 278 | 49.38 / 35.92 |
| Extra pitch motion | 523 / 334 | 63.86 / 43.15 | 459 / 258 | 56.21 / 33.33 |
| Fixed-inventory reassignment | 812 / 364 | 44.83 / 47.03 | 771 / 310 | 40.21 / 40.05 |
| Denser teaching | 493 / 325 | 65.92 / 41.99 | 382 / 252 | 65.97 / 32.56 |
| Near-trained | 612 / 335 | 54.74 / 43.28 | 498 / 204 | 40.96 / 26.36 |
| Far-trained | 660 / 377 | 57.12 / 48.71 | 611 / 307 | 50.25 / 39.66 |
| **Both rooms** | **528 / 346** | **65.53 / 44.70** | **438 / 264** | **60.27 / 34.11** |

The primary reader traded coverage for precision. On the Near take,
260 correct references were retained, 86 gained and 118 lost. On
the Far take, 232 were retained, 32 gained and 123 lost. These are
diagnostics of the preserved assignments after grading.

Of 774 commanded attacks, 317 share pitch and time with at least one
other event. The frozen reader found 163 and 162 of these in Near
and Far. The primary found 111 and 95. Even the denser teaching
condition found only 105 and 94. On the other 457 commands, counts
changed from 215 to 235 in Near and from 193 to 169 in Far. The
adaptation did not solve the doubling problem.

### Which sections returned?

Counts below pool both takes, giving 1,548 reference events. F1 in
this table comes from the pooled counts. A zero-reference section
has no interpretable recall. Extraneous detections still count in
the overall score. The keyboard labels distinguish the treble and
bass staves. The alto command line is labeled Voice.

| Section | Reference | Frozen predicted | Correct | F1 | Adapted predicted | Correct | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flute | 90 | 45 | 14 | 20.74 | 23 | 7 | 12.39 |
| Oboe | 88 | 175 | 58 | 44.11 | 11 | 10 | 20.20 |
| Clarinet | 128 | 180 | 27 | 17.53 | 62 | 23 | 24.21 |
| Bassoon | 94 | 186 | 60 | 42.86 | 32 | 22 | 34.92 |
| Horn | 102 | 104 | 23 | 22.33 | 20 | 11 | 18.03 |
| Trumpet | 12 | 1 | 1 | 15.38 | 2 | 0 | 0.00 |
| Trombone | 14 | 0 | 0 | 0.00 | 12 | 7 | 53.85 |
| Timpani | 18 | 0 | 0 | 0.00 | 12 | 2 | 13.33 |
| Violin | 282 | 284 | 211 | 74.56 | 219 | 192 | 76.65 |
| Viola | 108 | 154 | 36 | 27.48 | 111 | 27 | 24.66 |
| Cello | 146 | 168 | 104 | 66.24 | 69 | 59 | 54.88 |
| Double bass | 44 | 78 | 43 | 70.49 | 84 | 38 | 59.38 |
| Voice | 172 | 173 | 156 | 90.43 | 181 | 155 | 87.82 |
| Low voices | 0 | 35 | 0 | — | 35 | 0 | — |
| Harp | 198 | 0 | 0 | 0.00 | 57 | 50 | 39.22 |
| Harp bass | 52 | 0 | 0 | 0.00 | 9 | 7 | 22.95 |
| Piccolo | 0 | 0 | 0 | — | 19 | 0 | — |
| Tuba | 0 | 0 | 0 | — | 8 | 0 | — |
| Percussion | 0 | 0 | 0 | — | 0 | 0 | — |
| Organ | 0 | 0 | 0 | — | 0 | 0 | — |
| Organ bass | 0 | 0 | 0 | — | 0 | 0 | — |

The adapted reader found new plucked and low brass attacks but
lost many oboe, bassoon and cello notes. Timpani recovery was just
two of eighteen. Voice precision fell with almost unchanged correct
counts. The adapted system also emitted 62 attacks assigned to
sections absent from the source, up from 35. No roster filter
suppresses these errors.

## Provenance and verification

1. The split in `39bca39` predates the new fits. Prior work includes
   [synthetic timbre experiments](simulation.md) and
   [inter-performance corroboration](corroboration.md). The present
   experiment supplies one anonymous waveform at a time and uses
   no other take of the work as confirmation.
2. Commit `b95fd82dce51f4797c850bd4ecfce1539c24026e` fixes the
   generators, detector, model digests, controls, thresholds, code
   and grading rules before either reserved waveform was created.
   The [renderer](../../scripts/selfplay_audio.py) used seed 46071
   and saved only content-addressed evaluation audio.
3. For each waveform the [forecast command](../../scripts/selfplay_forecast.py)
   made a new temporary tree with a verified software and model
   allowlist. It copied one file called `take.wav`. The
   [worker](../../scripts/selfplay_worker.py) ran in a fresh Python
   process with an independent cache. Its directory contained no
   target generator, known note positions, answer file, room map,
   historical music, teacher ledger or companion audio. This
   describes process and file separation. It is not a security sandbox.
4. Commit `18f61a3b93d87ee998e1c0506ff120269a47af6f` published all
   first forecasts. Only then did the [grader](../../scripts/selfplay_grade.py)
   regenerate the commands and both waveforms. The anonymous input
   hashes matched the fresh waveforms exactly. Each of the 22 readings
   was graded. An independent recount using sparse bipartite matching
   reproduced every match count, including the individual sections.
   The primary’s largest matched onset deviations were 32.4 and
   48.1 ms, explaining why the 50 and 100 ms counts coincide.

The original teaching and supplementary audio passes took 19.74 s
and 14.19 s on CPU. The frozen GPU detector took 364 and 247 s
respectively. The CPU calibration and selection took 25.21 s.
Rendering the two target rooms took 25.92 s. Their sequential
listeners took 77.74 s on the shared RTX 3090 with a maximum
reserved CUDA pool of 6,020,923,392 bytes. Regeneration and
grading took 24.48 s. The offline audition took 18.84 s on CPU.
All six generated WAVs and MIDI files reproduced byte for byte
on a second pass. Chromium playback, seek, room and reading changes
were checked on desktop and phone layouts.

| Artifact | SHA-256 |
| --- | --- |
| Listener bundle | `95c97431d9a7a555b855485ee4215e4159562d1d0119127e102543f7d9c7a83e` |
| Fitting seal | `3ad148ad5406b4152f2a6ed6e0cc18c5ba7ab05282701c21fd6f1a0d08c0ecfb` |
| Anonymous audio seal | `81fddd1725ddc9a2faddfe552fda54d4641be8972311cbd5d51132b26c7002a6` |
| Forecast seal | `35dc6a5d9a9707778a5f6fa74861659f2a8e57b0acc2a116bd0c56a60edf6f12` |
| `outputs/selfplay/grade.json` | `6c4cd2a1e079fe7b44c68a1f0ae0fa80ac23373097cdb08f177c28b9c65c7867` |
| `audition/listen.html` | `01db1250d368d995156fa7a8d3aa5084c4df40e395ce12b54ee526d4f92c1832` |
| `audition/receipt.json` | `ad4d1cb287496d269d423a5496e0996623755f1e0c23aa79bcafd39e80fde549` |

## Verify or reproduce the run

A later change deferred the optional detector import for CPU-only
test collection. The [archive verifier](../../scripts/verify_study.py)
checks the exact earlier Python blobs from Git and still checks every
asset and prediction against its recorded digest. All seven seals and
the reproduced audition were verified this way on the newer tree.

```bash
python -m scripts.verify_study outputs/selfplay/first \
  35dc6a5d9a9707778a5f6fa74861659f2a8e57b0acc2a116bd0c56a60edf6f12 \
  --revision b95fd82dce51f4797c850bd4ecfce1539c24026e
python -m scripts.selfplay_listen --out runs/selfplay/replay
```

For a new run of the original experiment, use the pre-prediction
source revision `b95fd82dce51f4797c850bd4ecfce1539c24026e`. The local [five-view detector](orchestral-evidence.md),
its verified section models and the [visiting orchestra](visiting.md)
banks must already be installed. Keep prior recordings, weights,
generated performances, caches, predictions and scores local under
their existing terms. The [training code](../../scripts/selfplay_fit.py)
pins the four upstream seals. A fresh extraction on different hardware
may have different hashes and requires a separately recorded chain
of decisions. Do not overwrite or replace the original forecasts.

From the repository root in an environment with these existing assets
and fresh selfplay folders, run the teaching and fitting stages.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m scripts.selfplay_music
python -m scripts.selfplay_observe
python -m scripts.selfplay_doubles
python -m scripts.selfplay_observe_doubles
python -m scripts.selfplay_fit
```

Check the published decision and the model digest before releasing
the evaluation audio. The code check uses the exact pre-prediction
revision and expects it to be in the local repository’s history.

```bash
python -m scripts.selfplay_audio b95fd82dce51f4797c850bd4ecfce1539c24026e
audio=$(sha256sum runs/selfplay/unknown/seal.json | cut -d ' ' -f1)
python -m scripts.selfplay_forecast "$audio"
forecast=$(sha256sum outputs/selfplay/first/seal.json | cut -d ' ' -f1)
echo "$forecast"
```

Preserve and independently verify the prediction seal before grading.
The listening example and its tests were added after grading. Use
the later source tree with the archive verifier to replay those files.

```bash
python -m scripts.selfplay_grade "$forecast"
```

Back on the later source tree with the same local artifacts, run the
audition and its tests.

```bash
python -m scripts.selfplay_listen
python -m pytest -q tests/test_selfplay*.py
```
