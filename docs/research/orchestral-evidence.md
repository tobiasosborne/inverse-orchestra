# Three readings of one movement

The [evidence adapter](../../experiments/orchestral_evidence/listen.py)
preserved **all 8,812 original attacks** on Movement II of the
[DuPage Symphony Orchestra performance](https://archive.org/details/dupageso-2004-05-22),
Barbara Schubert conducting, recorded by Eric Pancer. Every attack field
matched the joint reading from [the original pipeline](../../symphony/transcribe.py).
The other two readings isolate duration transfer and a change of detector.

This is a development check of the software boundary. It uses no reference
score, alignment, grade, roster or movement-specific timing. Agreement with
an earlier detector cannot establish transcription accuracy.

## Call the reader

Use the five already cached [views](../../experiments/sections/views.py) and
the trusted local bundles from the [joint reader](symphony.md) and
[polyphony experiment](polyphony.md). Both loaders check pinned receipts.
The cache reader verifies the waveform, producer and contents of each view.
The adapter compares each supplied array with its verified slot and checks
the waveform and cache files again at the end.

```python
from pathlib import Path
from experiments.orchestral_evidence import dependencies, listen
from experiments.provenance import file_sha256
from experiments.sections.views import VIEWS, Views

path = Path("data/mahler/2.mp3")
cache = Views()
key = file_sha256(path)
views = [cache.load(view, key) for view in VIEWS]
inputs = [path, *dependencies(cache, key)]
result = listen(views, path, cache=cache)
```

Include the caller's own source and settings alongside `inputs` when freezing
a new experiment. The three attack tuples contain concert MIDI pitches,
absolute seconds, section and provisional desk, velocity, confidence,
affinity and source index.

- `result.joint` uses the pinned joint detector at .25, including additional
  families at .36 and unpitched percussion from the original single-view
  reader. Every path uses the same unpitched hits. No such hit passed on
  this movement. Of 88 groups, 48 missed the confidence threshold and 40
  took the separate timpani route.
- `result.retimed` changes only the end field. Distinct original onsets on
  one pitch compete one-to-one for raw proposals within 35 ms. Simultaneous
  parts share the matched proposal but take separate duration ratios.
  This [probe](../../experiments/polyphony/fixed.py) found 6,434 of 6,435
  eligible onset groups. It changed 8,808 holds. Three additional-family
  events and one unmatched onset stayed intact.
- `result.alternative` uses the [second detector](polyphony.md) with the
  context changes below. The neutral reading has 8,124 attacks, including
  67 second chairs. Its source indices belong to a different proposal list.

**A matching onset is insufficient evidence of the section.** Of the 8,808
transferred holds, 6,272 corresponded to accepted sections in the alternative
reading. Another 2,303 were below threshold and 233 lost to a neighboring
proposal. The median end moved 14 ms later. There were 1,666 changes over
100 ms in absolute value, including one shortening of 3.45 seconds.
Keep duration transfer a diagnostic. The adapter checks every resulting
event against the matched ratio and the complete original record.

## What happens at a boundary

The [context pass](../../experiments/orchestral_evidence/context.py) uses
21-second margins for initial grouping. It rejoins all owned rows before
building the graph and timing inputs. Spectral analysis uses 12-second tiles
and active notes from the full proposal list. The scoring interval retains
at least 64 nearby starts on either side where available, the 2.5-second
continuation neighborhood and 32 further starts past the latest release,
including boundary ties. Only after scoring are the central rows selected.

A chord can occupy all sixteen learned neighbor slots. Where a direction
has no weight, the adapter looks across the preceding or following
65 ms–2.5 s interval and can add one link using the existing continuation
kernel. Its unnormalized weight must reach .025. This preserves the original
links and restored 988 directional inputs across both graph classifiers
on 610 proposals. These are inference changes to a frozen model. The
additional links have no independent accuracy grade. Waveform and neural
working sets use windows, but the complete proposal list and audit grow with
the movement. Very long releases can enlarge a scoring interval.

Changing `window_s` from 36 to 49 shifted processing boundaries. No selected
pitch, source, section or desk changed in either diagnostic. Maximum
alternative release difference was 0.054 microseconds and the largest
section score difference was under 0.00000018. Floating-point changes close
to a threshold could still change a decision on another recording.

With `tuning="recording"`, an estimate from the beginning of the waveform
moves both the short and long harmonic analysis windows. The shift was
+4.80 cents. It removed 53 and added 52 alternative attacks. On the fixed
inventory 2,167 end times moved by more than 1 ms relative to neutral.
This measures sensitivity. Keep the default `tuning="neutral"` until the
change can be tested independently. The primary reading is identical under
both conditions.

## Audit a decision

`result.audit` is JSON-compatible. It records the two model receipts, the
five cache identities, mono routing, tuning and thresholds. Event and
proposal indices start at zero. Use `joint.events[i].source` to locate the
proposal for the original attack. For an adjusted hold, follow
`retimed.events[i].offer` into `alternative.proposals` and inspect the
outcome at the original section index.

| Audit field | Interpretation |
| --- | --- |
| `proposals[].views` | Raw row in each view, or −1 for no vote |
| `proposals[].scores` and `outcomes` | One value and decision per section. The legend distinguishes one or two chairs, range, threshold, stronger neighbor and separate percussion. |
| `same_view_loss` | Proposal, view, omitted raw row, winning raw row and signed start difference in seconds |
| `suppressed` | Proposal, section, stronger proposal and signed start difference |
| `added_links` | Classifier, proposal, neighbor and direction, with 0 for predecessor and 1 for successor |

All 50,321 raw observations were accounted for exactly once. The original
reader took 43,592 votes for 12,733 proposals and discarded 6,729 same-view
neighbors. Of those, 1,425 were at least 24 ms from the winning vote. They
could include true reattacks or duplicate detections. The alternative kept
all observations for 15,078 proposals. Later suppression removed 127
section candidates in the original reading and 661 in the alternative.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.evidence_movement --workers 3
```

The [check](../../scripts/evidence_movement.py) reserves a new run, records
an independent baseline and saves all three settings as numeric arrays
and compressed JSON audits under `runs/orchestral-evidence/movement/`.
The summary is `outputs/orchestral-evidence/measurements.json`. Use fresh
`--run` and `--report` paths to repeat it. The first seal was
`3e97286e02993be04293acd3b8b8362dbfc6f5dd8e430f647e72aad2e07910ff`.

The three concurrent calls took 73–78 seconds each on CPU. The full command
took 100.4 seconds wall time including the baseline, compression and
verification. Peak resident memory was about 1.1 GiB per process. One
compressed audit occupies 6.8 MiB. The upstream view extraction is excluded.

## Produce a movement draft

After preparing the pinned orchestral models and [conductor](conductor.md) and
[unit](denomination.md) fits, place an audio file under an ignored path in the
repository. Use a new directory for the study. This command accepts existing
verified acoustic caches and writes the base reading by default. Include
`--all-readings` to see the [ten comparisons](../../benchmarks/classical-reader.md).
The separate classical transfer study has a stricter input gate and starts
from a clean cache.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.movement_study read runs/concert.wav --out outputs/concert-study --all-readings
python -m scripts.movement_study publish outputs/concert-study "$MOVEMENT_SEAL" \
    --out outputs/concert-edition --title "Study score" --expression --workers 4
python -m scripts.study_desk single outputs/concert-edition/ledger.json \
    outputs/concert-edition/edition/conductor.pdf outputs/concert-edition/readback/mix.wav \
    --out outputs/concert-desk
```

Set `MOVEMENT_SEAL` to the digest printed by the reading step. The publisher
verifies the input history and every submitted file. It takes the saved
score, optional display fields and instrument bank. Paper and WAV files,
including any [editorial suggestions](expression.md), remain local.
