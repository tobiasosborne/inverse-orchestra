# Hearing *Urlicht* in two concerts

**A second recording helped the weaker vocal reading.** In DuPage, two
recordings recovered 93 sung pitches in order against 69 with one.
In Amsterdam the same procedure lost three matches and reduced extra
proposals. Both comparisons use the [first printed vocal reference](urlicht-print.md)
and two **previously examined** recordings. Treat these numbers as
development evidence for melody extraction. They give no credit for
placing a note at a particular beat or bar.

[Single-performance trial and credits](urlicht.md) · [Clock comparison in the Andante](performances.md)

## Two different questions

The pitch-order test counts the longest common subsequence of heard MIDI
pitches and 129 pitches read from the print. Each attack can serve once.
Here F1 equals twice the number of matches divided by 129 plus the number
of proposals. The table shows matches / proposals and F1 in percent.

The last column per recording compares the predicted pitch at five
instants per second with the independently prepared MIDI vocal proxy.
The [grader](../../scripts/bridge_grade.py) aligns the full proxy orchestra
to that concert only after the two vocal forecasts are sealed. This
alignment supplies timing information and sustained notes get more
weight. No such alignment enters the order test.

| Vocal evidence | Amsterdam hits / proposed | Order | Aligned frames | DuPage hits / proposed | Order | Aligned frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 114 / 138 | 85.39 | 80.36 | 69 / 82 | 65.40 | 67.52 |
| **Paired** | **111 / 124** | **87.75** | **80.48** | **93 / 100** | **81.22** | **77.07** |
| Half as much influence | 111 / 129 | 86.05 | 80.36 | 87 / 94 | 78.03 | 74.44 |
| Geometric mean | 110 / 121 | 88.00 | 80.51 | 83 / 89 | 76.15 | 73.03 |
| Without local pitch support | 111 / 124 | 87.75 | 80.48 | 97 / 103 | 83.62 | 77.75 |
| Without local alignment gate | 107 / 111 | 89.17 | 80.72 | 107 / 110 | 89.54 | 82.42 |
| Other performance alone | 68 / 79 | 65.38 | 66.50 | 114 / 140 | 84.76 | 79.58 |
| Paired with 13 s displacement | 111 / 126 | 87.06 | 80.48 | 72 / 87 | 66.67 | 64.78 |

The Amsterdam gain is largely pruning. Its misplaced partner does nearly
as well. The weaker DuPage recording benefits from the right time map,
but an even simpler strategy beats the paired rule there. Mapping the
Amsterdam evidence to DuPage and ignoring the local singer gives 84.76%
order F1. The converse loses almost twenty points. Removing local gating
gives the largest order F1 here, while admitting precisely the risk of
copying a different performance where the match is poor. None of these
ablation results changes the primary choice.

## What was shared

1. [Synchronize](../../experiments/bridge/sync.py) the two mixtures in
   time at 25 frames per second, before reading any pitches from the note
   detector. Estimate fractional tuning, then test relative shifts of
   zero and ±1 semitone. Require 0.04 extra similarity over displaced
   controls to change register. Amsterdam and DuPage needed no shift.
2. Check the [ordinary spectral path](../../experiments/performances/warp.py)
   against a second search running backwards, with a wider band and more
   emphasis on transients. The median difference was 40 ms, 95th
   percentile 360 ms and maximum 960 ms. Spectral agreement averaged
   0.702 versus 0.415 for a straight stretch and 0.393 for displaced
   readings. Agreement between algorithms can still conceal a shared error.
3. Give greater influence to a partner when those two paths agree
   and the local similarity beats nearby offsets. 64.89% of 5,768 path
   points retained some weight. The [vocal decoder](../../experiments/bridge/voice.py)
   blends the entire pitch field relative to the local rest score. It
   attenuates increases without local acoustic support. It also mixes
   attack evidence and detects the notes anew on each target timeline.
   With no trusted partner it returns the independent input. The original
   pitch arrays and note estimates had to reproduce before pairing.

## Where the gate fails

On the same exposed Beethoven excerpts as the [earlier controls](performances.md),
115 of 120 genuine pairs and none of 120 duration-matched impostors
passed. The 80 recordings appear repeatedly across those trials.
Shifting the second feature array up one semitone on one pair per excerpt
gave the correct reverse shift in 20 of 20 and accepted 19 pairs. This
tests a register offset in features, with no change to instrumental
tone or the waveform.

We also removed a central stretch of at most four seconds from the
features of one take per excerpt and compared each with its intact
self. All 20 passed globally. Across the missing frames, an average of
**16.58%** per excerpt still got a positive weight, even though no
corresponding passage existed. This is a failure of local protection.
Check repeats and cuts independently before borrowing a phrase.

## Reproduction

Use the local inputs of the two [vocal studies](urlicht.md) and fresh
destinations. The [paired forecast](../../scripts/bridge_voice.py) and
its grade bind their own declared inputs. Known-work development used
the current working files before their publication in Git.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.bridge_voice --out outputs/bridge/prediction
python -m scripts.bridge_grade outputs/bridge/prediction "$PAIR_SEAL" --out outputs/bridge/grade
python -m scripts.bridge_controls --out runs/bridge/check --workers 8
python -m pytest -q tests/test_bridge.py tests/test_performance_pair.py
```

Set `PAIR_SEAL` to the digest printed by the forecast. These are the
original run receipts.

| Record | SHA-256 |
| --- | --- |
| First paired prediction | `8c688669e9cd9a711a33768e43efb1de676493300a7b9edbf9301db5ec9c3227` |
| Comparison | `2ed8cafcaba0d68a6e61ccf762a310682acff5d2461d7ea039faf6679aca6db1` |
| Alignment controls | `0b62a2ea0d4691fde0f5c206ead25ab57cdc2c55ad3609473c26b5a9248a6c3a` |
