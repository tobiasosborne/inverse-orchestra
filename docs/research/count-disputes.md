# Following two concerts through the same score

**The first large change in the Scherzo appears in both an automated audio comparison and a separate test against MIDI.** Matching the two recordings by sound, we found the DuPage draft one bar ahead at Amsterdam 4:30.7 and five bars behind at 5:11.5. The [earlier reference-based diagnosis](scherzo-print.md#why-three-extra-bars-do-so-much-damage) had placed the loss of a steady offset around 4:49. The audio comparison alone cannot assign fault, choose a written unit, or tell us how many bars belong in the printed score.

This is a development study on two already examined performances of Mahler II. The question and choice of example came after grading. No answer key, instrument assignments or proposed notes enter the audio alignment. No editor or transcriber uses the results. Both books remain unchanged.

## Listen at the boundary

Open `outputs/count-disputes/index.html` or choose **Follow both concerts** in the [listening library](study-library.md). Movement III starts at the last supported window of the earlier count. Try the **+1** and **−5** endpoints of the first change.

Each card plays the source concert or its synthetic score for up to ten seconds. A new play starts from the indicated cue. Compare the attacks and the vertical barlines on the rolls, or open either full desk at the displayed bar. Only the starting instants have been matched across recordings. The music runs at each conductor's own tempo and mix level. The drawn notes use the written spans. The readback follows its own barline times and may shift within each bar.

The plot uses six seconds per window on the DuPage clock. Drag or use the arrow keys to visit a window. A grey mark has enough local evidence to listen. Green marks also belong to a sequence with a stable whole-bar offset. Gaps disable both cards. To share a local position, use a fragment such as `#movement=3&window=55`. The windows are numbered from zero.

## Evidence and limits

The [runner](../../scripts/count_disputes.py) checks the source hashes and two sets of five published ledgers. These are the [DuPage](symphony.md) and [Amsterdam](festival.md) volumes, including the recovered Amsterdam finale with the separately estimated choir. The Andante here is the original 3/4 reading in each book. The [earlier two-way Andante desk](duo-desk.md) instead uses two 3/8 alternatives and plots the opposite sign.

1. For each pair, form a [forward and reverse match](bridge.md) on spectra and attacks in the audio. Compare the best path with shifted competitors. The whole-recording check passed on all five pairs, without needing a semitone shift. This does not certify local matches. In particular, similar repeated passages can produce convincing wrong links.
2. Every 50 ms, require local support of at least 0.20 and both score clocks to cover the paired times. Interpolate the fractional progress between each pair of successive barlines. Count the initial partial measure as one interval even if it is displayed as bar zero.
3. [Subtract](../../experiments/count_disputes.py) the Amsterdam position from DuPage. A window of at least three seconds with at least half the sampled positions supported gets a cue at its middle supported sample. Its difference is the median across all supported positions. The two displayed labels are for one instant and need not subtract to that median.
4. Only retain an integer offset if the notated meters agree on the supported samples and the 75th percentile of the absolute error from that integer is at most 0.20 bar. Two or more adjacent windows at that integer make one stable run. Each change compares the last window of a run with the first of the next. Record intervening windows and never join across a gap.

| Movement | Bars, DuPage / Amsterdam | Supported time samples | Cue windows / total | Windows in stable runs | Runs | Changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| I | 744 / 928 | 88.23% | 200 / 222 | 126 | 11 | 8 |
| II | 302 / 312 | 86.57% | 90 / 104 | 71 | 8 | 4 |
| III | 587 / 585 | 91.60% | 107 / 115 | 84 | 7 | 5 |
| IV | 226 / 106 | 74.60% | 39 / 50 | 0 | 0 | 0 |
| V | 777 / 835 | 74.09% | 274 / 355 | 0 | 0 | 0 |

Zero changes in IV and V mean there was no basis for a call. In IV both drafts say 6/8 but their measure rates diverge. In V they say 4/4 and 6/8. A perfectly constant difference would still miss a shared scale or origin error. All thresholds are engineering choices on development material. The table counts evidence, **not correctness**.

### Five places to inspect in Movement III

The times name the two supported cues that bracket a change. The change could have happened anywhere between them. The third window pair is particularly short and the earlier run only just meets the two-window threshold.

| DuPage cues | Amsterdam cues | DuPage minus Amsterdam | Intervening windows |
| --- | --- | ---: | ---: |
| 4:50.2 → 5:33.0 | 4:30.7 → 5:11.5 | +1 → −5 | 6 |
| 5:45.0 → 6:33.0 | 5:21.5 → 6:01.0 | −5 → −3 | 7 |
| 6:39.0 → 6:51.0 | 6:06.4 → 6:17.6 | −3 → −4 | 1 |
| 8:56.2 → 9:27.7 | 8:16.9 → 8:44.1 | −4 → −2 | 4 |
| 9:57.0 → 10:27.0 | 9:11.4 → 9:37.0 | −2 → +2 | 4 |

The fourth change also brackets the MIDI diagnostic's transition around Amsterdam 8:30. The fifth one, near the end, illustrates why a change alone should never authorize an edit. The leading MIDI offset in Amsterdam stayed constant across that interval. Both comparisons reuse the Amsterdam estimate, so these checks are dependent.

## Reproduction

The first comparison used `03ae545`. With the local releases, original recordings, retained working WAVs and two full study desks present, verify its ten files and build a fresh page.

```bash
seal=96049576882bf068d13f341be9785c9e941d82159f69e0a68684fcc40acb3ee1
python -m scripts.verify_study outputs/count-disputes/first "$seal"
python -m scripts.count_review --out outputs/count-disputes/inspection.html
```

For a fresh comparison, run `python -m scripts.count_disputes --out outputs/count-disputes/repeat`. Supply the newly printed digest and directory with `--seal` and `--comparison` to `scripts.count_review`. The default HTML path is `outputs/count-disputes/index.html`. The builder refuses overwrites. It checks both ledger hashes, labels, meters, times, linked WAV paths, durations and each proposed cue. It does not authenticate every local media byte in the two published desks.

The [tests](../../tests/test_count_disputes.py) cover missing alignment, different signatures, changes, partial measures and time outside the score. [Page fixtures](../../tests/test_count_review.py) check the distinction between the recording and playback clocks, disabled gap controls and swapped files. An offline Chromium run played all twenty real and synthesized tracks, exercised movement and bar links and checked mobile layout.

Recordings remain local. See [DuPage and Amsterdam credits](duo-desk.md#recording-credits) and [the Amsterdam source terms](festival.md#three-new-inputs-and-an-interrupted-attempt).
