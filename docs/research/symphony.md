# The first integrated symphony draft

**The system now produces an entire study edition and can play it. Its musical accuracy still falls well short of a rehearsal score.** The [first protocol](../../benchmarks/symphony-first.md) kept the transcriber separate from the reference editions. Both the DuPage and Beethoven recordings had been used during development.

## What reached the page

The [input](https://archive.org/details/dupageso-2004-05-22) was the DuPage Symphony Orchestra with soloists and chorus, conducted by Barbara Schubert and recorded by Eric Pancer on 22 May 2004. The five audio files supplied movement boundaries. The reader got no composer, roster, meter, key, tempo, lyrics, score or MIDI. Titles and credits were added at publication.

A [listener](../../experiments/sections/views.py) hears each mixture at three playback rates, with the channels offered separately where available. Pitches and times return to the concert coordinates. A [second classifier](../../experiments/sections/fit.py) combines the proposed attacks with their neighbors and instrument votes. The [clock](conductor.md) and [notation reader](../../symphony/quantize.py) supply alternative written positions and durations. The [score](../../symphony/score.py) stores both the performance estimates and the selected written spans.

| Movement | Detected attacks | Written attacks | Inferred bars | Parts | Conductor pages | Part pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| I | 17,266 | 17,173 | 744 | 26 | 86 | 179 |
| II | 8,812 | 8,746 | 302 | 21 | 35 | 64 |
| III | 12,933 | 12,923 | 587 | 20 | 64 | 111 |
| IV | 954 | 953 | 226 | 22 | 11 | 33 |
| V | 16,250 | 16,135 | 777 | 24 | 92 | 180 |
| Total | 56,215 | 55,930 | 2,636 | 113 | 288 | 567 |

Parts are counted separately for each movement. These are counts of **predictions**, including possible false desks. The prototype can omit same-pitch attacks at the same written position. The 285 unselected observations remain in the ledgers. The first attempt on IV failed all three readers because a vocal score exceeded the accepted confidence range. The [original records](../../benchmarks/symphony-first-seals.json) are preserved. [The volume](../../benchmarks/symphony-editions.json) uses the joint reading and the bounded retry on IV.

[Publication](symphony-publish.md) checked concert MusicXML, written MusicXML, player XML and both MIDI files against the ledger. Four parts in I needed ordinary page breaking after LilyPond could not honor page turns. The second volume compiled without warnings. PDF checks include page counts, dimensions, metadata, nonempty content and visual spot checks. They do not read individual PDF notes. The original book digest is `6a9f1d8ae7c886db23fa0e44ad46403ca5f37493e4bdbdb190ccf503282eca85`.

The [orchestral player](section-play.md) generated 5,055.73 seconds of stereo readback in 554.24 seconds on six CPU workers, after transcription. Pitches, score time, written lengths and estimated velocities came from the ledger. The synthesized voices contain no words. There are also apparent vocal assignments in instrumental movements. The first playback used player version 1. Its internal score hash used a different serialization from the saved ledger. The pinned playback reports separately record the actual file hashes. Version 2 uses the same canonical ledger digest throughout.

## What survived comparison with music

On Movement II the reader printed 3/4. The independently checked sample uses 3/8. All 39 initial part-bar cells failed the meter requirement. The [expanded audit](andante-audit.md) of 342 attacks across 148 cells likewise scores zero under the strict written rule. The [longer clock model](longform.md) improved some passage positions while retaining the wrong unit. [Equivalent duration spellings](denomination.md) remain a fundamental ambiguity.

At five frames per second, pitch activity after audio-to-MIDI alignment scored 66.13% F1 for the single view, 65.57% for joint and 65.61% with additional desk doublings. This proxy loses unisons, desk identity and literal bar positions. Neither that measure nor the engraving checks establish written accuracy elsewhere in the symphony.

### Beethoven comparison

The [original training audit](provenance.md) uses BSED 01–10. All takes of each pair of excerpts were excluded from the first stage while producing training observations for that pair. The new comparison uses four interpretations each of BSED 13–20, with historical tuning and possible shared symphonies. All 240 attempts over 80 recordings and three methods exported successfully.

| Pooled F1 on 32 exposed recordings | Single | Joint | Joint with extra desks |
| --- | ---: | ---: | ---: |
| Pitch and onset within 100 ms | 66.19% | 67.32% | 67.09% |
| Also correct instrument section | 49.61% | 54.14% | 54.07% |
| Section and exact written onset | 22.91% | 23.89% | 24.31% |
| Also exact duration | 13.26% | 13.04% | 13.35% |
| Also correct desk | 11.72% | 11.42% | 11.70% |

Written comparison requires the correct absolute bar, meter, sounding pitch and rational position. It joins ties in the delivered XML. The [earlier notation reader](beethoven-written.md) scored 9.94% on the exact section and duration measure. The new single reader uses the old attack detector with a different clock and notation reader.

| Passage | Single attack | Joint attack | Single written | Joint written | Extra desks written |
| --- | ---: | ---: | ---: | ---: | ---: |
| 13 | 73.4 | 74.2 | 9.2 | 0.0 | 0.0 |
| 14 | 30.7 | 34.7 | 0.0 | 0.0 | 0.0 |
| 15 | 65.6 | 68.1 | 42.5 | 42.2 | 41.9 |
| 16 | 42.9 | 49.5 | 25.4 | 29.8 | 29.7 |
| 17 | 47.5 | 54.5 | 19.6 | 21.9 | 21.8 |
| 18 | 63.5 | 61.8 | 0.9 | 1.0 | 1.0 |
| 19 | 42.1 | 50.4 | 0.2 | 0.5 | 0.6 |
| 20 | 44.6 | 49.9 | 20.9 | 16.8 | 27.3 |

These are section F1 percentages pooled within passage. Giving passages equal weight, joint improved the attack grade by 4.11 percentage points over single, with a paired 95% bootstrap interval of +1.83 to +6.21. The exact written change was −0.81 points, interval −3.68 to +1.64. The bootstrap resamples eight passages with 20,000 draws and seed 6251. The [duration follow-up](values.md) isolated one way to improve the page without changing the attacks.

## Repeat or audit

Use the [research environment](../getting-started.md), the [section model](provenance.md), the [trained clock](conductor.md) and the [instrument bank](library.md). The following describes a fresh local experiment after preparing those assets. Preserve each printed digest separately. Use the actual section model digest printed by the fit in place of `PROFILE`. Never use model files from an untrusted source.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.fetch models mahler bsed
python -m scripts.sections_audio --bsed data/mahler/{1..5}.mp3
python -m scripts.sections_fit
python -m scripts.symphony_round --profile "$PROFILE" --bsed --out outputs/symphony/replay-beethoven
python -m scripts.symphony_beethoven --root outputs/symphony/replay-beethoven --seal "$BEETHOVEN_SEAL"
python -m scripts.symphony_round --profile "$PROFILE" --out outputs/symphony/replay data/mahler/{1..5}.mp3
```

A fresh experiment produces its own receipts. The original volume commands require the exact [five historical ledgers](../../benchmarks/symphony-editions.json), their input files, the original prediction folders and the corresponding Git history. With that local archive, `python -m scripts.symphony_check` verifies the two pinned reports, all movement predictions, publications and readback files. Run `python -m scripts.symphony_editions --out outputs/symphony/new-book` to re-engrave them or `python -m scripts.symphony_perform --out outputs/symphony/new-playback` to use the current player. New playback differs from the original because the motion seed is anchored to the written note. Keep all generated material local.

## Repeated attacks at the same written position

A [second placement pass](../../symphony/placement.py) starts from the same
detected events, desks and tempo curves. It preserves any legal ordering of
same-key attacks. When they collide, it finds distinct slots in time order
within 135 ms. The objective first keeps as many notes as possible, then
favors supported attacks and the original rhythmic interpretation. A dense
run of at least four distinct attacks can request finer subdivisions. An
unplaceable event stays in the ledger with a reason in the decision report.

On these five drafts, the ordinary grid left two unresolved bass attacks in
the finale. With the local subdivisions, all 56,215 observations appeared
once in the exported notes. The pass moved 302 proposed positions, including
the ones that originally collided. The largest displacement from the recorded
attack was 119 ms rounded up. Reopening XML and MIDI succeeded for all five
movements. This checks conservation of the observations. A detected tremolo,
a false reattack or an incorrect instrument can still be musically wrong.

Run `python -m scripts.symphony_placement` with the original archive. It
creates a separate comparison under `outputs/symphony/reassigned`. It
leaves the first predictions, volume and audio intact.
