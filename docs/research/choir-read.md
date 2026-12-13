# Four voices in the finale

The [first frozen reading](../../benchmarks/choir-read-first.json) of the DuPage finale scored **64.70% pitch-set F1** against the aligned MIDI proxy. The [solo reader](aria.md) got 31.78%, the four strongest raw voice votes with a calibrated cutoff got 46.13%, and raw votes with the new reader's total pitch budget got 55.76%. Requiring the correct soprano, alto, tenor or bass part reduced the new reader to **39.70%**. This is a useful source of simultaneous pitches for review. The part assignments need much more work.

This entire concert comparison is **development** on a previously exposed recording. The input is audio with previously cached acoustic observations. There is no score lookup, named passage, work-specific schedule or movement-dependent switch in the reader. Source `de863d6` and the 0.30 cutoff preceded inference. The primary evidence, four estimated lines, dynamics, playback MIDI and listening interval were hashed before opening the proxy. The receipt was published at `8ba4acf` before grading.

## What was measured

The [grader](../../scripts/choir_read_grade.py) uses the [same alignment as Aria](../../scripts/aria_proxy.py). It warps one full MIDI performance to a spectrum of the whole recording, then uses that one path for all methods and all four parts. Reference vocal pitches come from the four named vocal tracks. Isolating those tracks kept all tempo changes and delta ticks. Their union reproduced the previous vocal mask exactly. Sampling the recomputed solo stream also agreed with the archived one at every comparison time.

A hit requires the exact concert MIDI pitch at a 200 ms cell center. The primary set measure merges doublings. Assigning a note to the wrong part hurts only the separate role score. The MIDI is a different performance and an approximate arrangement. Its warping error, instrumentation, sustained durations and representation of solo, choral and divided parts all affect the result. No frame measure verifies bar placement, written duration, articulation, words, individual singers or the start of a new note at the same pitch.

| DuPage V, complete proxy | Pitch F1 | Precision | Recall | Pitch F1 on simultaneous frames | Voicing F1 | False vocal frames |
|---|---:|---:|---:|---:|---:|---:|
| Archived solo | 31.78 | 70.93 | 20.48 | 31.30 | 70.94 | 6.86 |
| Top raw votes | 46.13 | 74.26 | 33.46 | 49.91 | 67.78 | 6.36 |
| Raw votes at matched budget | 55.76 | 67.30 | 47.60 | 63.81 | 72.15 | 10.72 |
| New acoustic networks alone | 45.99 | 48.44 | 43.78 | 58.88 | 64.56 | 22.83 |
| Combined without phrase gate | 57.21 | 79.49 | 44.68 | 61.77 | 75.03 | 5.92 |
| Combined without transposing the new networks | 63.24 | 78.56 | 52.92 | 68.89 | 78.20 | 5.94 |
| **Combined primary** | **64.70** | **78.00** | **55.28** | **70.79** | **78.31** | **6.60** |
| Secondary agreement rule | 65.29 | 79.79 | 55.26 | 71.15 | 78.97 | 5.76 |
| Secondary wider cutoff | 67.32 | 67.83 | 66.81 | 77.89 | 76.11 | 12.43 |
| Secondary stricter cutoff | 54.84 | 83.03 | 40.95 | 58.31 | 75.25 | 3.60 |

All values are percentages. Simultaneous frames have at least two distinct reference pitches. False vocal frames count the fraction of reference-silent cells with any predicted voice. The wider cutoff gains recall at nearly twice the primary false-alarm rate. It does not replace the first prediction. The matched control takes at most four nonzero raw voice votes per instant in descending score order across the recording. The budget matches at the original 25 Hz resolution before resampling. At 5 Hz it gives 5,847 estimates versus 5,859 for the primary.

- **Coverage.** The 2,126.928 s recording gave 10,635 proxy cells, 2,834 with a reference voice. The primary predicted singing at 2,670 times, covered 76.04% of the voiced times and recovered the entire set exactly on 23.08%. It matched 4,570 of 8,267 expected pitch cells, including 4,237 of 7,355 on simultaneous frames. The single-pitch subset scored 49.33% F1. Linear stretching of the reference gave 14.72% overall and a circular 30 s displacement after alignment gave 7.49%.
- **Extra pitches.** Of 1,289 unmatched predicted pitches, 806 were in 515 reference-silent cells (103 s) and 483 were at times when some other singing was expected. A false alarm here is disagreement with the proxy. Real vocal material missing from it could be counted wrong.
- **Capacity.** The count of distinct expected pitches from zero through seven was 7,801, 912, 354, 317, 710, 423, 85 and 33 frames respectively. In 541 cells the proxy needs more than four distinct pitches. Even perfect four-pitch selection would miss at least 692 cells. Counting pitch with part rather than merging unisons yields 9,701 expected role-pitch cells. The primary recovered 3,089. Individual role F1 was 43.61% soprano, 37.56% alto, 36.85% tenor and 41.33% bass.

## Independent mixture controls

The [training material](../../scripts/choir_read_data.py) uses the local [singing sources and terms](../../benchmarks/singing.md). Cantoría is restricted to noncommercial research. All four synchronized voices are used in each work. Training has CEA, EJB, HCB, LBM and LJT, keeping all movements together, calibration has LNG and RRC, and the four held works are SSS, THM, VBP and YSM. These are new pieces for this fit but the singers recur. To test unfamiliar singers separately, each independent mixture combines four distinct Vocadito singers drawn from the existing held singer split. Their unrelated songs do not make a natural choir. No SATB role is assumed for those four tracks.

For accompaniment we used earlier local instrumental recordings. Training uses the Albinoni oboe adagio, Glazunov cello and Mendelssohn nocturne, calibration two Mussorgsky excerpts, and evaluation the Borodin and Saint-Saëns excerpts. These works are separate from the sung material and musically unrelated to it. Training also uses [original instrumental exercises](portfolio.md) and new sustained progressions rendered with pooled [Cantabile](cantabile.md) vowel profiles. The two fits used 2,048 and [1,792](../../scripts/choir_read_expand.py) eight-second examples, sharing source populations. They vary speed, voice dropouts, gain, room decay and the spread of unison arrivals. The second draw adds stronger room and filter variation and artificial instrumental accompaniment. Neither fit started with trained vocal weights. The combined method uses existing pretrained readers as additional inputs, so these splits guarantee separation for the new fits only.

We sealed the 224 held forecasts before reading their pitch contours. Each Cantoría condition uses the same 36 nonoverlapping foreground windows, with 36 paired instrumental windows for the mixed cases. The crowd condition adds delayed, moving copies and a room response. Equal and quiet mean 0 and −6 dB for the combined vocal sound relative to the accompaniment by the short-time level rule. The repeats are statistically dependent. All measurements below are pooled frame F1 at 25 Hz in percent. The last column also requires the correct part.

| Held material | Solo | Raw | Matched raw | Networks | Combined | Combined with part |
|---|---:|---:|---:|---:|---:|---:|
| Cantoría alone | 40.57 | 84.41 | 84.99 | 84.24 | 85.47 | 74.53 |
| Equal | 36.14 | 76.32 | 76.09 | 74.84 | 79.99 | 67.54 |
| Quiet | 30.01 | 68.52 | 69.16 | 66.09 | 73.41 | 60.13 |
| Crowd | 34.58 | 64.66 | 69.52 | 78.11 | 78.62 | 64.98 |
| Independent singers | 29.74 | 33.10 | 36.34 | 32.52 | 39.44 | — |

The Cantoría targets are automatic CREPE estimates, rounded to the nearest semitone. Values below 0.20 confidence count as silence. Values between 0.20 and 0.60 and out-of-range estimates are unknown. All four roles must be known to grade a pitch set, giving 5,205 of 7,200 eligible frames in each Cantoría condition. Part scoring uses each role's own known times. The independent set uses 4,800 frames of supplied contours. The four-work means at equal level were 79.50% combined versus 76.48% raw, with gains on all four works. At the quieter level the combined reader lost to raw votes on YSM.

The 56 orchestra-only clips contributed 11,200 frames. The combined reader marked 555 as sung (4.96%, 22.2 s, 648 pitch cells), of which 541 came from the Saint-Saëns recording. This is worse than 1.15% for raw votes and better than 22.83% for the new networks alone. Confusion with particular instrumental lines remains a material limitation.

## How to inspect the result

The [network](../../experiments/choir_read/model.py) has 111,038 parameters. It tracks local harmonic contrast, pitch drift, attacks, register and neighboring intervals with three analysis window sizes. Separate outputs estimate one distribution including rests per section, an unordered set and a voice count. We [fit](../../scripts/choir_read_fit.py) each network for 26 epochs and chose checkpoints 14 and 24 on calibration mixtures. [Listening](../../experiments/choir_read/read.py) averages the two models over overlapping windows at concert pitch and shifts of −3, +3 and −6 semitones, restoring time and pitch before pooling.

[Combination](../../experiments/choir_read/decode.py) blends network estimates with instrumentation votes, support for the pitch from any instrument and agreement with the [register reader](aria.md). A temporal gate rewards agreement over phrases. The [calibration](../../scripts/choir_read_round.py) optimizes a common objective per method, averaging the four Cantoría conditions, adding 0.10 times the independent-mixture score and subtracting 0.45 times the instrumental false-alarm rate. The primary was fixed as the combined method. The system keeps at most four distinct active pitches and scores their ordered assignments to four slots by learned support, register and continuity. This cannot express crossing voices, duplicate a unison or assign several pitches to one line. The [controlled views](../../scripts/choir_read_views.py) use the mixture and two pitch shifts. The [concert forecast](../../scripts/choir_read_forecast.py) also uses the two precomputed channel views.

The sealed 25 Hz output contains 1,179 estimated events, with 314 soprano, 392 alto, 289 tenor and 184 bass. The CSV stores concert pitches and approximate start and end levels from mixture RMS and pitch support. The MIDI uses a millisecond time base with one second per quarter for interchange. It carries no inferred meter. Both describe sounding events only.

For a wordless audition, open `outputs/choir-read/listen/index.html` offline or play `choir.wav`. The [listening script](../../scripts/choir_read_listen.py) starts from sealed estimated events alone. The forecast chose 24 s beginning at 25:07.2 by coverage, support and continuity before alignment. The excerpt contains 69 events and a 2.7 s room tail. Three generated singers per part sing a common vowel. The display follows the estimated lines with mute and solo controls. It illustrates the estimate and provides no independent evidence for accuracy. No concert samples or released voices are embedded.

## Reproduction and receipts

This study needs the existing private Cantoría/Vocadito sources, prepared instrumental beds, paired exercises, local Dettato and Lied weights, Cantabile bank, and the same five concert views and six register views as Aria. All study outputs stay local. Start with fresh choir-read directories. Retain the printed digests independently. The following helper passes a fresh run's digest to the next stage. Training time and system details can change new receipts.

```sh
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export DETTATO_WEIGHTS="$PWD/weights"
python -m pytest -q tests/test_choir_read*.py
choir_seal() {
    sha256sum "$1/seal.json" | cut -d' ' -f1
}
base=runs/choir-read
out=outputs/choir-read
for part in train dev test
do
    python -m scripts.choir_read_data "$part"
done
train=$(choir_seal "$base/audio/train")
dev=$(choir_seal "$base/audio/dev")
test_audio=$(choir_seal "$base/audio/test")
python -m scripts.choir_read_fit "$train" "$dev"
python -m scripts.choir_read_expand "$train" "$dev" --workers 3
python -m scripts.choir_read_fit "$(choir_seal "$base/augmented/train")" \
    "$(choir_seal "$base/augmented/dev")" --data "$base/augmented" \
    --out "$base/ensemble" --seed 981
python -m scripts.choir_read_views dev "$dev"
python -m scripts.choir_read_round dev "$dev" "$(choir_seal "$base/views/dev")" \
    --fit "$base/fit" "$(choir_seal "$base/fit")" \
    --fit "$base/ensemble" "$(choir_seal "$base/ensemble")"
cfg=$(sha256sum "$base/calibration/config.json" | cut -d' ' -f1)
python -m scripts.choir_read_views test "$test_audio"
python -m scripts.choir_read_round test "$test_audio" \
    "$(choir_seal "$base/views/test")" --digest "$cfg"
python -m scripts.choir_read_forecast data/mahler/5.mp3 --digest "$cfg"
held=$(choir_seal "$out/held")
concert=$(choir_seal "$out/concert")
```

Record the forecasts before opening either grader.

```sh
python -m scripts.choir_read_grade held "$held"
python -m scripts.choir_read_grade concert "$concert"
python -m scripts.choir_read_listen "$concert"
```

The two GPU fits took 101 and 86 seconds wall time. Register and section comparisons took 352 and 512 seconds on development and held clips. Peak reserved PyTorch memory was about 4.13 GiB. Reading the whole finale using the caches took 24 seconds and grading took 33 seconds. We rechecked 15 receipts against separately logged digests covering 37 outputs and 53 declared source files.

| Local stage | SHA-256 of seal.json |
|---|---|
| First fit | `2bd76d19121064d67c2838d4813238717281f4ad11431c4480d076fcaf85041d` |
| Second fit | `e209ffe2d9f9f11a35b683537c103e4c801bc4b410b0d72d3a3cfb8e109b6087` |
| Calibration | `56e36a6e1005ae15b67815f2fde72b3146b44d3ac9782ff05b9b13c422871070` |
| Held forecast | `e8409b2f03dfd54a9991152ec68c58d6776e5abe9072b2f6ee60ee5f79f8ef73` |
| Concert forecast | `2da89ba9a94a058b42f17acf39db8b8d3cd3a0ffd39c11057a193ac500efdb42` |
| Held grade | `8cd50265d31051b06993517128d34fe7d9db08dbcf5f9a6eb27024d68caec914` |
| Concert grade | `cc20acf6c3e60f1a2db423f1f47db434ab918bc79564de24b9308c809e39b13e` |
| Audition | `9487eb66af728a7142390f0abe59e2af1505944b8e3f7ca1ff445ae8128c9c8c` |

## Development follow-up on unisons and divided sections

After seeing the first grade, we investigated whether a four-pitch limit explained the missed notes. The [coverage experiment](../../scripts/choir_read_coverage.py) uses the same two acoustic networks, register evidence and instrument votes. It first verifies that it can reproduce every original primary pitch cell on the concert and mixture sets. It then seals a new set of predictions before another grading pass. No reference enters the reader. Both sets are now exposed development material, and **the original four-line forecast remains the transfer candidate**.

A moving estimate of whether any parts are active and whether several sound together changes the pitch threshold from 0.375 in quiet regions toward 0.144 during sustained chords. A second change permits up to eight distinct pitches. Where there are more than four, every section receives one or two consecutive pitches in descending register order. With fewer than four, the reader may assign a pitch to two adjacent sections. This uses a continuity cost between chord runs, a register prior and the original role estimates. It cannot represent every voicing, and apparent doublings are hypotheses about a mixed sound.

| DuPage V development | Pitch F1 | Precision | Recall | Simultaneous F1 | False vocal frames | Role F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original four lines | 64.70 | 78.00 | 55.28 | 70.79 | 6.60 | 39.70 |
| Original pitches with reassignment | 64.70 | 78.00 | 55.28 | 70.79 | 6.60 | 39.91 |
| Original pitches allowing unisons | 64.70 | 78.00 | 55.28 | 70.79 | 6.60 | 41.22 |
| Eight pitches at the original cutoff | 64.93 | 77.92 | 55.66 | 71.07 | 6.60 | — |
| Eight pitches at 0.15 everywhere | 66.34 | 58.92 | 75.88 | 80.79 | 18.01 | — |
| Adaptive cutoff, four pitches | 69.01 | 75.32 | 63.67 | 76.28 | 6.08 | — |
| Four pitches, matched budget | 69.39 | 73.22 | 65.94 | 77.40 | 7.01 | — |
| Adaptive with divided sections | 70.26 | 74.04 | 66.84 | 77.67 | 6.08 | 42.64 |
| Adaptive with divisions and unisons | 70.26 | 74.04 | 66.84 | 77.67 | 6.08 | 43.23 |

A dash indicates a pitch-only control. The matched control ranks the strongest four candidates per instant by support relative to the local threshold, then selects the same total number of 25 Hz pitch cells as the divided reading. The 5 Hz totals differ slightly, 7,445 versus 7,464. The adaptive threshold accounts for most of the gain. At the original cutoff the larger capacity adds just 46 pitch cells, 31 correct.

The full follow-up found 5,526 of 8,267 expected pitches. Relative to the first reading it added 1,696 predictions with 964 hits and withdrew 91 with eight hits. The proportion of voiced frames with every pitch exactly right rose from 23.08% to 28.69%. The false vocal time fell from 103.0 to 94.8 seconds, yet the number of pitches proposed during reference silence **increased from 806 to 964**. A circular 30 s reference shift gave 8.11% pitch F1.

At 5 Hz the reader split a section on 356 frames and assigned 209 pitch cells to two roles. With up to two pitches per section and optional unisons it recovered 3,755 of 9,701 expected role-pitch cells from 7,673 estimates. Soprano and bass F1 rose to 48.88% and 49.73%. Alto fell to 36.87% and tenor rose to 38.04%. A larger choir model still makes substantial mistakes in the inner parts.

The cost of allowing more voices is visible on the four-singer controls. Equal-level pitch F1 fell from 79.99% to 74.94%, quiet from 73.41% to 69.57%, and crowd from 78.62% to 76.16%. Equal-level role F1 fell from 67.54% to 62.62%. On unrelated independent singers pitch F1 rose from 39.44% to 42.86%. Orchestra-only false vocal frames declined from 4.96% to 4.30%. A future reader needs evidence for when the extra lines are warranted.

With the archived first study present, the following commands reproduce the development comparison. The first step also writes `outputs/choir-read/development/coverage.csv` in performance seconds. This is separate from the primary audition and four-line MIDI.

```sh
python -m scripts.choir_read_coverage
coverage=$(sha256sum outputs/choir-read/development/seal.json | cut -d' ' -f1)
python -m scripts.choir_read_coverage --grade "$coverage"
```

The development prediction took 42 seconds and its grade 39 seconds. The seals were `f4a1f64ee0071c8dccbb41d603b60129058b3fe806bac408049602eb0cfa5641` for predictions and `d3557e3324eb162ab43e8280c82909fb027a7794d001531c260040d5be1d9b60` for the grade.
