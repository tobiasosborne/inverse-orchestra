# Classical orchestral transfer: print-only review

The frozen transfer target was Joseph Haydn, *Symphony No. 100 in G major*, Hob. I:100, fourth movement. The performance is by Das Orchester Tsumugi, conducted by Takashi Inoue, recorded at Fukuoka Symphony Hall on 10 March 2024. The uploader identifies the recording as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see the [IMSLP work catalogue](https://imslp.org/wiki/Symphony_No.100_(Haydn,_Joseph)) and [performer page](https://imslp.org/wiki/Category:Das_Orchester_Tsumugi). The selection was made from catalogue metadata before target acquisition and without measuring the model's output. Pretrained-model exposure and corpus-wide absence cannot be established.

The frozen primary `integrated` prediction has **2 exact part-identity matches among 485 in-scope predicted and 457 reference attacks**, F1 **0.004246**. Section projection has 4 matches among 487 in-scope predictions and 457 references, F1 **0.008475**. These are exact scores on the reviewed cells, not movement-wide accuracy estimates. A separate sensitivity analysis removes an editorially disputed cell and its section partner: the primary retains 2 matches among 470 predictions and 443 references, F1 **0.004381**; section projection retains 4 among 472 and 443, F1 **0.008743**.

## Provenance and isolation

The primary source was the public-domain Breitkopf und Härtel full-score print, Leipzig, estimated 1857, plate 9507 ([catalogue PDF](https://imslp.org/images/a/a7/PMLP07580-JHaydn_Symphony_No.100_fullscore_bh1857.pdf), IMSLP file 546542), SHA-256 `664edcb2d93ffd20c230ca339dade58f5012a2d31666a96800cae5e8aefe5245`. The comparison source was the separately engraved public-domain C. F. Peters print, Leipzig, 1874, plate 5654 ([catalogue PDF](https://imslp.org/images/8/80/PMLP07580-153_IMSLP284343-PMLP461683-Hayd_Sinf_2.pdf), IMSLP file 494072), SHA-256 `6b47bbfcb54018781dcb25db4f0662adefda1cc4f6a1ced3e5234894b33f2c23`. Despite the secondary filename, the scanned score was checked visually to be the selected work. The prints have different engraving and layout but may share sources and editorial errors. Neither the restricted machine-readable edition nor a symbolic reference was acquired.

This was **one agent's review, without a human check**. Both editions were inspected in all eight selected windows; the source-only part policy and sample were fixed and hashed before the sealed prediction chair metadata was read. The sample contains 457 attack records in 358 of 360 preregistered source-part/measure cells. The two omitted cells are the whole affected section in a measure whose shared-staff individual voices were unresolved. Cells without an attack include complete rests and continuations tied in from earlier measures; they are not all silent. Source wind duplications and written-to-concert transpositions follow the private source-only mapping. Unpitched percussion and grace notes are excluded.

The later engraving uses tremolo shorthand where the primary prints twelve separate measured attacks in one cell. The two prints therefore do not independently confirm those twelve events one for one. The separately labeled sensitivity sample removes that whole two-member section/measure, including its other two attacks, to keep section projection complete. It has 356 covered cells and 443 reference attacks. Other tremolo markings are interpreted literally as the notated sustained values, and ties are joined. Editorial notation, voice assignment, pitch spelling, performance repeats, and score-to-performance alignment remain possible error sources.

The predeclared rule selects eight three-measure windows in physical engraved order, counting the opening fragment and preserving written repeat endings. Independently run image-line detection on the two scans gave the same physical-bar count; the sampled locations and selected page transitions were checked visually across the two editions, but **the intervening measures were not exhaustively hand counted**. A common counting mistake or editorial ancestry could remain. The local sample and source mapping are private and are not distributed with this document. The prediction is never shifted or fitted to the reference.

The source-only primary sample SHA-256 is `43199c2713ef404779f9506c29ce4eb09f9e1a07784eeb739c02760222831b3d`, the source mapping decisions SHA-256 is `c8a555fc003cfd7cf3577a853b7be8c31b460e519e2bb527056c87a1a4193923`, and the sensitivity sample SHA-256 is `9da1df22465a2f2e7f3b31bb48d8a825efca10f5995ae83947f4c66a0001866a`. The local `runs/classical/private/reference/grade-digests.sha256` records the source, seal, mappings, reviews, and all grade digests.

The acquisition used the exact catalogue-pinned compressed recording: 11,297,789 bytes, SHA-1 `f199b2a59bc9b4db6c102fea1432ef4225a469e8`, SHA-256 `e5f68ce324e139b823a92f4d42b87848359643d5f27e37a822bf55b9bdb1f8de`. The anonymous PCM SHA-256 is `98eb565d0dff1b0babd0376997c05d1ed0cad8cae5807aa71d9429d4082dba1f`. A direct catalogue request returned HTML rather than the pinned audio; the same bytes were acquired from IMSLP's [documented public mirror](https://imslp.org/wiki/IMSLP:Mirroring), using its [corresponding audio file](https://vmirror.imslp.org/files/imglnks/usimg/d/da/IMSLP907152-PMLP7580-5._Haydn_Symphony_No._100_IV_Finale.mp3), with the original downloader enforcing the size and SHA-1. No sign-in, license acceptance, challenge bypass, target-audio listening, or reference access before the score seal was used.

## Results

The protocol and fixed roster are in [benchmarks/classical.md](../../benchmarks/classical.md). Each entry below is matches / in-scope predicted attacks / reference attacks. F1 uses `2 * matches / (predicted + reference)`. Section projection preserves multiplicity while collapsing the fixed chair labels. Predictions outside covered cells are reported separately and are not false positives in these partial-cell scores. `Earlier` and `integrated` have the same concert XML hash and are not independent predictions.

| Fixed arm | Part matches / predicted / reference | Part F1 | Section matches / predicted / reference | Section F1 | Part predictions outside coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| integrated (primary) | 2 / 485 / 457 | 0.004246 | 4 / 487 / 457 | 0.008475 | 8,615 |
| alternative | 5 / 465 / 457 | 0.010846 | 7 / 471 / 457 | 0.015086 | 7,965 |
| earlier | 2 / 485 / 457 | 0.004246 | 4 / 487 / 457 | 0.008475 | 8,615 |
| legacy | 4 / 487 / 457 | 0.008475 | 6 / 489 / 457 | 0.012685 | 8,615 |
| local | 0 / 560 / 457 | 0 | 0 / 570 / 457 | 0 | 8,540 |
| longer | 0 / 494 / 457 | 0 | 0 / 497 / 457 | 0 | 8,606 |
| regroup | 0 / 485 / 457 | 0 | 0 / 487 / 457 | 0 | 8,615 |
| retimed | 5 / 485 / 457 | 0.010616 | 7 / 487 / 457 | 0.014831 | 8,615 |
| shorter | 0 / 504 / 457 | 0 | 0 / 506 / 457 | 0 | 8,596 |
| untreated | 4 / 485 / 457 | 0.008493 | 6 / 487 / 457 | 0.012712 | 8,615 |

| Arm | Sensitivity part matches / predicted / reference | Part F1 | Sensitivity section matches / predicted / reference | Section F1 |
| --- | ---: | ---: | ---: | ---: |
| integrated | 2 / 470 / 443 | 0.004381 | 4 / 472 / 443 | 0.008743 |
| alternative | 4 / 451 / 443 | 0.008949 | 6 / 457 / 443 | 0.013333 |
| earlier | 2 / 470 / 443 | 0.004381 | 4 / 472 / 443 | 0.008743 |
| legacy | 3 / 472 / 443 | 0.006557 | 5 / 474 / 443 | 0.010905 |
| local | 0 / 545 / 443 | 0 | 0 / 555 / 443 | 0 |
| longer | 0 / 479 / 443 | 0 | 0 / 482 / 443 | 0 |
| regroup | 0 / 470 / 443 | 0 | 0 / 472 / 443 | 0 |
| retimed | 4 / 470 / 443 | 0.008762 | 6 / 472 / 443 | 0.013115 |
| shorter | 0 / 489 / 443 | 0 | 0 / 491 / 443 | 0 |
| untreated | 3 / 470 / 443 | 0.006572 | 5 / 472 / 443 | 0.010929 |

For integrated, all 24 sampled source bar ordinals exist in the prediction and agree in meter. Twenty-three also agree in measure extent. The prediction has 388 measures in total. This checks only local grid shape and does not prove that musical locations correspond, particularly where performance repeats differ from literal written order. The exact grade also requires identity, absolute physical bar, meter, extent, onset, concert pitch and spelling, and complete tied duration to agree. No tempo fitting, bar shifts, pitch tolerance or permutation is applied.

The existing command sets `primary_protocol` based only on the variant name and comparison mode. Consequently it also sets that flag in the integrated **sensitivity** output. Use the sample hash and filename to identify that secondary analysis. The primary file and reference remain untouched.

## Local verification and replay

With the local ignored bundle and sealed outputs present, from the repository root:

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.classical_gate verify \
  --seal runs/classical/first-seal.json \
  --seal-sha256 e4b5cb7d73e0384133b72cd6862e57655e1aeabf4a9e61f65f5ee242fe60d3e0
sha256sum --check runs/classical/private/reference/grade-digests.sha256
python -m pytest -q tests/test_classical*.py
```

The integrated primary can be replayed to a **new** local output path; the grader refuses to overwrite an existing grade:

```bash
python -m scripts.classical_sample_grade \
  --seal runs/classical/first-seal.json \
  --seal-sha256 e4b5cb7d73e0384133b72cd6862e57655e1aeabf4a9e61f65f5ee242fe60d3e0 \
  --prediction outputs/classical/integrated/concert.musicxml \
  --prediction-sha256 0dfd792a1debf2880f29bf94754515d7d2c320d384b85feca44429c0d06a2429 \
  --sample runs/classical/private/reference/sample.json \
  --sample-sha256 43199c2713ef404779f9506c29ce4eb09f9e1a07784eeb739c02760222831b3d \
  --mapping runs/classical/private/reference/mapping-integrated.json \
  --mapping-sha256 9ed05d09ab7234904e0bc863a72f5e1546b718b3ae3d42d73939c8c4fa34cc27 \
  --review runs/classical/private/reference/review-integrated.json \
  --review-sha256 a1be13133e8b1ce5cba6a596cdcd1d526e135b4b25a592acefcb30890d4471de \
  --output outputs/classical/grade-print-integrated-replay.json
```

The original integrated grade SHA-256 is `f9b285b3d171ca6a1a0d2d8a2bef29fddccb2b058cf4fa4869fcaf9f58872cb1`; a replay to a separate path was byte identical. Ten-arm result files and the derived sensitivity files are local under `outputs/classical/`; private scripts preserve the exact CLI arguments and use exclusive writes. The public mirror helper's no-network routing test is `PYTHONPATH="$PWD" python runs/classical/work/transport_acquire.py --self-test`. On a clean isolated copy with the original pinned candidate and freeze, running that helper without `--self-test` uses the documented mirror and the unchanged original acquisition verifier; it refuses changed inputs and existing outputs. For the image-line candidate detector, see `scripts/classical_review_bars.py`; its outputs require visual review and do not by themselves establish bar identity. The focused classical suite passed 32 tests; `make check` passed 538 tests and its repository and lint checks.

To reproduce the two candidate counts from the retained scan-page images, write to fresh private output paths:

```bash
python -m scripts.classical_review_bars \
  --images 'runs/classical/private/reference/pages/p-*.png' \
  --band 0.12:0.91 --height 500 --min-x 100 --right-margin 15 --skip-first \
  --output runs/classical/private/reference/replay-barlines-primary.json
python -m scripts.classical_review_bars \
  --images 'runs/classical/private/reference/secondary-pages/s-*.png' \
  --band 0.09:0.49 --band 0.51:0.91 --height 420 --distance 11 \
  --min-x 85 --right-margin 14 --skip-first \
  --output runs/classical/private/reference/replay-barlines-secondary.json
```

The source images were rendered at 120 dpi from the two PDFs using `pdftoppm -png`. The primary movement occupies PDF pages 60–101 and the secondary PDF pages 37–52. These parameters reproduce the candidate detections, not an independent manual verification. The PDFs, images and numeric reference stay local.


## Performance order for later diagnostics

The original grade compares physical bar ordinals. Its 337 source columns
include partial bars and repeat endings. An independent, print-only review
produced a separate repeat traversal after the first grade. It follows
physical bars 1–9 twice, then 10–51, 10–50 and 52–337. Its 387 occurrences
include partial measures that meet at repeat signs. The resulting duration
is 1,149½ quarter notes. The review examined both repeat boundaries in
both prints plus an overview of the Peters edition and selected Breitkopf
pages. Some intervening measure lengths remain assumptions. The players
could also have skipped a repeat.

The local guide has SHA-256
`e1ba7cdac4ac777278c94a38bdf4bc66774cee286f7cbf172867d05994e29933`.
Use it in separate development diagnostics only. The reader never gets a
print, repeat instruction or passage count. No later comparison can
replace the original [frozen trial](../../benchmarks/classical-seal.json).

The local study edition has a 50-page conductor score and 20 parts.
It uses the original primary ledger, with dynamics added at publication.
A separate [playback](colours.md#full-movement-playback) uses the measured
attack times and the new timpani model. All notes in both recordings
come from that same transcription.

### Comparing against the performed order

We [re-read the sealed MusicXML](../../scripts/classical_path_check.py)
on the elapsed quarter axis implied by that guide. This is a separate
development diagnostic. It includes both occurrences of sampled repeats,
omits any bar whose source coverage is incomplete and counts every
predicted part in the remaining intervals. The comparison has 503
reference and 588 predicted attacks. It checks positions from quarter
zero, with no offset. Only 42 match pitch and onset, 30 also match
section, 22 also match part, and seven also match spelling and duration.
The respective F1 values are 7.70%, 5.50%, 4.03% and 1.28%. The different
scope and axis prevent a direct comparison to the primary grade.

For diagnosis only, we then searched up to 24 quarters either way in
half-quarter steps **using the reference pitches**. In the two occurrences
of bars 48–50 the closest pattern lies half a quarter earlier in the
prediction. In bars 96–98 it lies 3½ quarters earlier. From the sample
starting at 144 through the last sample, all six complete intervals have
the strongest pitch agreement 14½ quarters later. The opening theme allows
several plausible matches. These local alignments can reuse predictions
and cannot serve as new grades.

The first time map starts at 0.82 s. Two inferred attacks near 0.63 s
fell outside it. In one fast passage the inferred duration of a bar drops
from about 0.86 to 0.58 s and then recovers. These are testable causes for
the observed drift. They do not prove which timing convention the players
used.

Run `python -m scripts.classical_path_check --out outputs/movement/haydn-print-checked`
with the sealed performance and local print bundle. The first exploratory
report and the version that binds the loop variable explicitly are
byte-identical. The latter run has seal
`22b2691a0ffbd9c4180c29dfd762434f54eeeab3228e6288cd95d044e2131093`.
