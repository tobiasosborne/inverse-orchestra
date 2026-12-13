# Urlicht from a single historical recording

**The reader recovered much of the sung melody and failed to recover the
written meter.** The 1951 solo line gave 80.36% pitch-frame F1 on the
predeclared MIDI diagnostic. In a separate comparison with a complete
printed solo staff, 114 of 129 reference pitches occurred in the correct
order among 138 proposals. The exported score had **zero** exact written
matches.

The two results measure very different things. Following the melody is
useful for an audition. To give someone a part to rehearse, we also have
to get the pickup, tempo unit, changes of meter, silent passages and
written lengths right.

[Protocol](../../benchmarks/urlicht-transfer.md) ·
[Pre-acquisition freeze](../../benchmarks/urlicht-freeze.json) ·
[Forecast receipt](../../benchmarks/urlicht-forecast.json) ·
[Two-print audit](urlicht-print.md)

## A new performance of a familiar song

The [1951 source](../../benchmarks/urlicht-transfer.json) is Kathleen
Ferrier with Otto Klemperer and the Concertgebouw Orchestra. Liber Liber
lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The model had been developed on [DuPage in 2004](aria.md). The project
had already heard the Andante from the Amsterdam concert. Neither
performance nor the work represents a statistical sample of new music.

We [fixed](../../scripts/solo_transfer.py) the worker, its models, nine
solo methods and the comparison before acquiring the 1951 vocal audio.
We retained the first FLAC, all 47,125,733 decoded stereo frames at
192 kHz and their fingerprints. No metadata, reference, previous score
or other recording was mounted inside the [worker](../../scripts/solo_read.py).
The musical assumption was a single featured singer. The worker inferred
an orchestral score independently. It saved the solo candidates and
issued an independent solo part and a combined orchestral edition.
Commit `c8b59d9` pinned their first digests before comparison.

## The declared pitch comparison

The [diagnostic](../../scripts/solo_check.py) aligns the complete audio
spectrum to an independently prepared MIDI arrangement, using no detected
voice. It compares unique vocal pitches at the centers of 200 ms cells.
The fixed single-line reading matched **540** of 727 predicted and 617
reference pitch frames. Voicing F1 was 89.29%. The reader sang on
20.82% of proxy nonvocal frames. Roughly 4 out of 5 such frames stayed
quiet. The MIDI release convention and alignment uncertainty both
contribute to these numbers.

| Reader | Attacks | Pitch F1 | Precision | Recall | Linear time F1 | Shifted 30 s F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| General orchestra voice assignments | 160 | 53.91 | 49.86 | 58.67 | 3.94 | 1.79 |
| Primary solo | 138 | 80.36 | 74.28 | 87.52 | 13.06 | 6.25 |
| Constant silence cost | 142 | 78.60 | 71.33 | 87.52 | 12.76 | 6.55 |
| Original register with constant cost | 143 | 77.90 | 70.82 | 86.55 | 12.63 | 6.71 |
| Instrument votes alone | 162 | 67.59 | 64.64 | 70.83 | 12.95 | 5.26 |
| Register maximum alone | 168 | 68.82 | 58.08 | 84.44 | 12.49 | 5.94 |
| Any instrument and register evidence | 185 | 68.18 | 56.96 | 84.93 | 11.34 | 5.73 |
| No duration margins | 142 | 79.30 | 74.50 | 84.76 | 12.84 | 6.07 |
| Periodic motion | 142 | 79.02 | 72.81 | 86.39 | 13.01 | 6.23 |
| No explicit attack bonus | 105 | 79.29 | 73.15 | 86.55 | 12.72 | 6.24 |

F1s and rates are percentages. These controls can share observations and
errors. In particular removing the onset bonus changed the event count
much more than the frame result. Frame agreement cannot verify attack
boundaries or syllables.

## Comparing the delivered line to the print

The [print grader](../../scripts/solo_print_grade.py) re-reads the
delivered MusicXML. Its strict key requires physical bar, meter, bar
extent, rational onset and duration after joining ties, sounding pitch
and spelling. The separate order diagnostic takes the longest common
subsequence of integer MIDI pitches. It disregards every timing choice
and can pair a pitch with the wrong occurrence of a repeated note.

| Recording | Heard events | Ordered pitch matches | Written events | Ordered matches on page | Measures | Exact written matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amsterdam | 138 | 114 | 137 | 113 | 106 | 0 |
| DuPage | 82 | 69 | 82 | 69 | 226 | 0 |
| Print | 129 | | 129 | | 69 | |

The print spans 263 quarters, including its initial fragment. Both
readers chose uniform 6/8. The print has five different time signatures.
Removing every meter and bar requirement but retaining elapsed quarter
position gave only one correct pitch onset and no correct spans in each
performance. The first Amsterdam solo attack at 0.52 s falls before
the original clock. It remains in the hearing and the omission log,
without being forced into the first bar. These are exploratory
comparisons. The Amsterdam edition was sealed before access to this
key. The DuPage reprint later used its frozen singer events and earlier
independent orchestral time map. Neither calculation uses a tempo or
bar correction from the reference.

One agent transcribed and compared two historically related prints.
No human certified the key. A subsequent MIDI check revealed an
accidental-persistence error. The original signed reference and a
separate **proxy-informed correction** of one pitch give identical
match counts above. The first scoring script had an unused import.
Removing it and rescoring left both grade reports byte-identical.
The [reference report](urlicht-print.md) details the source conditions
and the MIDI's 55 shortened note lengths.

## Hearing the result

- The [solo writer](../../symphony/solo.py) retains all other instruments
  and their assigned notes. A separate singer timeline points back to the
  original vocal proposals. No audible vocal event gets deleted from the
  hearing when it falls beyond the score clock.
- The [performance fit](../../experiments/soloist/colour.py) measures
  harmonic peaks and periodic motion in the mixture. It stores a vowel
  choice, a bounded level trajectory and occasional breath and vowel
  transitions for a [wordless instrument](cantabile.md). The vowel choices
  are coarse colour controls. In Amsterdam the fit favors one vowel for
  106 of 138 attacks. Neither lyrics nor a person's identity are recovered.
- The [player](../../experiments/soloist/play.py) combines the timed line
  with independently played orchestral notes in a shared room model.
  Written playback uses a neutral vowel and only selected score events,
  the saved tempo map and IR velocity cues. It receives no fitted vowel
  session. The acoustic version includes all 138 vocal proposals.
- A separate offline process replayed the Amsterdam acoustic presentation
  with only the saved score, bounded controls, program, model files and
  system runtime. The concert recording and all reference material were
  inaccessible. All three 24-bit WAVs matched byte for byte, including
  the ensemble SHA-256
  `95de199940f01929fdf12ccd4d11fe9e785886431bc9232963bcff2a57908c6b`.
  This establishes reproducibility. It says nothing about listener
  preference or likeness to the original.

## Reproduction

The following commands require the pinned local [orchestral fits](symphony.md)
and [Schubert singer](lied.md). The release stages write once. Record
digests outside the experiment directories before taking the next step.

```bash
python -m scripts.solo_transfer plan
python -m scripts.solo_transfer acquire --digest "$PLAN"
python -m scripts.solo_transfer read --digest "$AUDIO"
python -m scripts.solo_check "$FORECAST"
python -m scripts.solo_editions amsterdam --out outputs/aria/editions/amsterdam
python -m scripts.solo_print_grade outputs/aria/editions/amsterdam "$EDITION" \
  --out outputs/aria/verified-print/amsterdam
```

With the local vocal and orchestral synthesis banks available, create
the control session once. Re-render either version without any audio
inputs, using the printed controls digest for the acoustic mode.

```bash
python -m scripts.solo_stage fit amsterdam
study=outputs/aria/audio/amsterdam
score=outputs/aria/editions/amsterdam/combined/ledger.json
python -m scripts.solo_stage render "$score" --out "$study/readback"
python -m scripts.solo_stage render "$score" --out "$study/performance" \
  --controls "$study/fit/controls.json" --digest "$CONTROLS"
```

The two local conductor editions contain 8 and 10 pages, for Amsterdam
and DuPage respectively. LilyPond compressed page 5 in Amsterdam by
0.6 staff spaces. The notation, lyric-free vocal parts and dynamics
require editorial review.

| Record | SHA-256 |
| --- | --- |
| Amsterdam proxy | `fc0d23d13d294db498a45a35d482308e4f747a710ee682a3c28d4e490d30bfb7` |
| Amsterdam reprint | `6f84756977c8b437747c3a230a0d22313f4f82e07acf021ec993eb00711d80fb` |
| DuPage reprint | `7cfc971d373d9efa3d99ed53eb96aa0c3a5739528f9ea7e0af12713c24efb534` |
| Amsterdam print grade | `3ec8a4513283787b846a28025624d9baa0aff59f33e088d083df1b4feab52ded` |
| DuPage print grade | `18e7248b6ee6a23477e0afd93344b26ae97982c39b4b86a9d5a1ba95e6d0d5ef` |
