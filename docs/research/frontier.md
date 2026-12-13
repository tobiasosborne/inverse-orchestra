# Can we beat leading transcription systems?

**On orchestral part assignment we beat two public systems. We do not have evidence of a general state-of-the-art score transcriber.** This is a retrospective comparison on known recordings, conducted on 13 December 2026. All 120 new baseline runs completed on one RTX 3090. No new models were trained.

The most informative reversal came from scoring the same four orchestral recordings twice. On the public PHENICX test, which ignores instrument names, we were 6.79 F1 points behind the published Dettato onset result. In an additional comparison requiring the correct instrument we led both local baselines on each selection. These questions require different outputs. The published predictions do not identify players, so the second comparison uses the full Dettato release.

[Aggregate data](../../benchmarks/frontier-results.json) · [Study design](../../benchmarks/frontier.md) · [YourMT3+ decision](../../benchmarks/frontier-peer.md) · [First forecasts](../../benchmarks/frontier-first.json) · [Independent model forecasts](../../benchmarks/frontier-peer-first.json)

## Three systems and three collections

- **Inverse Orchestra.** For the Beethoven Symphony Excerpt Dataset (BSED), we used the original single-recording decisions from the [corroboration study](corroboration.md), exactly reproduced in the [capacity study](section-headroom.md). For the University of Rochester Multi-Modal Music Performance (URMP) collection we used the sealed, roster-free `audio` reading of the [chamber trial](chamber-transfer.md). For PHENICX we ran the fixed orchestral section detector on the four newly prepared sums. It combines Dettato features from several views of the same recording with a classifier fitted on other Beethoven examples. This is a comparison of systems with different training and computation budgets. It does not isolate a single mechanism.
- **Dettato.** We ran the [released 2.0.1 package](https://pypi.org/project/dettato/2.0.1/) with its normal `transcribe` method, grouping and note repair. The project already uses this model, so this measures improvement over an important component of our own system. For PHENICX we also scored the [author’s released MIDI files](https://huggingface.co/datasets/kobimusic/dettato-benchmark/tree/ba77769c335f8ebb04938fe9f50dc6d1590b4eb2), the pre-repair note transcriber used in the published comparison. Its anonymous tracks are unsuitable for section grading.
- **YourMT3+.** The independent comparator was the authors’ [YPTF.MoE+Multi noPS demo](https://huggingface.co/spaces/mimbres/YourMT3/blob/5e66c1ea173a8186e0d20432b841d3180cc015b5/app.py), using its default checkpoint without pitch-shift training. We used the original model and decoder, retaining the detailed program predictions before the demo groups several named instruments into one playback patch. We also kept the demo MIDI. A local adapter reads the PCM through SoundFile, bypasses training and logging, checks the checkpoint digest, requires an exact parameter load and uses the original inference batch size of eight. This is our run, not the authors’ benchmark score.

The estimate is always made from one recording. The two new readers processed anonymously named recordings with no network or access to the project’s answers. The workers use a persistent model process for successive files. All fits and instrument choices were fixed in advance of this comparison. The earlier Inverse Orchestra outputs and the design itself have already benefited from work on these collections. Do not treat this as new blind material.

## Beethoven and chamber music

The primary local comparison requires an exact concert pitch and section with onset no more than 50 ms from the reference. Every match is one-to-one. Different players sharing a pitch count separately. The offset test additionally requires an ending within 50 ms or 20% of the reference duration, whichever is larger. Percussion without a defined pitch is excluded. Pitched timpani remain in scope. All F1 values below are percentages.

| Panel and measure | Dettato package | YourMT3+ | Inverse Orchestra |
| --- | ---: | ---: | ---: |
| Beethoven, **section and onset** | 20.21 | 21.64 | **49.14** |
| Beethoven, broader family and onset | 42.09 | 31.73 | 53.95 |
| Beethoven, section and both boundaries | 11.33 | 8.72 | 26.07 |
| Beethoven, pitch and onset only | 57.43 | 37.73 | 59.84 |
| Beethoven, pitch and both boundaries | 33.90 | 14.24 | 31.44 |
| Chamber, **section and onset** | 78.09 | **83.78** | 81.79 |
| Chamber, broader family and onset | 89.02 | 87.79 | 87.03 |
| Chamber, section and both boundaries | 65.89 | 74.97 | 69.14 |
| Chamber, pitch and onset only | 90.49 | 88.22 | 90.94 |
| Chamber, pitch and both boundaries | 76.53 | 77.89 | 76.83 |

**BSED.** We used the 32 real, A440-adjusted recordings of excerpts 13–20 and the note-level alignments. Average the four versions of each passage first, then the eight passages. Inverse Orchestra won the primary comparison on every recording against both entrants. Across the 12,260 reference attacks it found 5,893 matches in 11,714 predictions, Dettato 1,933 in 7,475 and YourMT3+ 2,281 in 9,193. The table averages F1 values rather than pooling those counts.

The section classifier saw BSED 01–10, with 11–12 used for earlier development. The public baselines received no comparable new fit. Our common labels require the named instrument but permit any player of it. The historical bassoon and trombone groupings are retained. Generic ensemble programs do not earn exact instrument credit. As in the historical comparator we count program 32 as double bass. Strings, winds, brass and percussion are the wider family test. The gap shrinks from +28.93 to +11.86 points against Dettato under this relaxation. Ignoring instrument identity altogether, it shrinks to +2.41. Requiring releases while ignoring identity reverses it to −2.47.

**URMP.** The 24 mono mixtures cover 17 works, each receiving equal weight after averaging its versions. The 24-recording means for the section test are 78.63, 82.63 and 81.63 in table order. There is substantial potential for training overlap. The [Dettato authors](https://kobi.music/research/dettato) report using solo recordings from URMP in synthetic mixtures. The [published MT3 split](https://huggingface.co/spaces/mimbres/YourMT3/blob/5e66c1ea173a8186e0d20432b841d3180cc015b5/amt/src/utils/preprocess/preprocess_urmp.py) tests IDs 01, 02, 12, 13, 24, 25, 31, 38 and 39. Our panel overlaps that test in only 02, 12 and 24. Twenty-one of our 24 recordings are in its training partition. Our own development panel uses 01, 13, 31 and 38. The original paper’s URMP table cannot be inserted into our comparison.

| Primary difference, Inverse Orchestra minus comparator | Points | Paired interval | Positive groups |
| --- | ---: | ---: | ---: |
| Beethoven minus Dettato | +28.93 | +23.60 to +33.48 | 8 of 8 |
| Beethoven minus YourMT3+ | +27.50 | +22.10 to +32.62 | 8 of 8 |
| Chamber minus Dettato | +3.69 | −2.88 to +10.54 | 11 of 17 |
| Chamber minus YourMT3+ | −2.00 | −8.34 to +4.06 | 9 of 17 |

Differences were calculated before rounding. Intervals use the 2.5th and 97.5th percentiles of 20,000 paired resamples of the groups, seed 6251. The eight Beethoven excerpts cover only four symphonies. Work and performer dependencies, the small number of groups and repeated development limit the interpretation of these intervals. A second implementation using chronological matching within labels reproduced 896 pitch and section tallies across 56 files, two tolerances and the two comparisons. This verifies counting with the same references and label conventions.

## The public PHENICX score

We used the [released mixture builder and scorer](https://huggingface.co/datasets/kobimusic/dettato-benchmark/tree/ba77769c335f8ebb04938fe9f50dc6d1590b4eb2/scripts) on **all four** PHENICX-Anechoic selections. The builder sums the supplied stems, resamples to 16 kHz, and writes mono 16-bit PCM. The scorer removes shorter overlaps of the same program and pitch in the reference. It counts every predicted pitched note, uses `mir_eval` matching with 50 ms and 50 cents, and scores frame occupancy every 62.5 ms. Unlike section grading, this protocol does not check the instrument. The MIDI conversion preserves overlapping attacks in distinct tracks at 960 ticks per quarter and 120 quarters per minute. We checked every estimate count after re-reading MIDI.

The published predictions reproduced all twelve printed recording scores and all three unrounded means. The work named Mahler here is a PHENICX selection. It is separate from the complete concert drafts of Mahler II. Results use percentages and equal piece weights.

| Source | Onset F1 | Frame F1 | Offset F1 |
| --- | ---: | ---: | ---: |
| Dettato transcriber, author MIDI | **71.19** | **83.29** | **39.98** |
| Dettato full package, local | 68.43 | 81.45 | 39.18 |
| YourMT3+ noPS, local | 55.97 | 56.59 | 19.57 |
| Inverse Orchestra, local | 64.40 | 79.65 | 36.07 |

| Selection, onset F1 | Dettato author | Dettato package | YourMT3+ | Inverse Orchestra |
| --- | ---: | ---: | ---: | ---: |
| Beethoven | 71.43 | 74.37 | 54.50 | 66.76 |
| Bruckner | 64.63 | 57.58 | 48.89 | 57.73 |
| Mahler | 67.72 | 60.55 | 55.11 | 62.71 |
| Mozart | 81.00 | 81.23 | 65.38 | 70.39 |

**Additional label check, designed after seeing the table.** We restored the program criterion on the same cleaned references. We scored the local, unrounded arrays under the common section matcher. Our reader scored 52.10% section-onset F1 against 41.43% from the full Dettato package and 39.46% from YourMT3+, winning on all four selections. Family scores were 57.89%, 54.26% and 48.23%. Requiring section and both boundaries gave 27.87%, 22.99% and 12.96%. The official MIDI predictions from the note-only model cannot enter these comparisons. Our onset-only F1 on unrounded arrays is 64.35% versus 64.40% in the serialized public test.

The [PHENICX material](https://www.upf.edu/web/mtg/phenicx-anechoic) is based on individual recordings and score-informed denoising. We used these recordings previously, including two works in a different [instrument-learning study](simulation.md). The listener under test used no such fitted player bank. These four mixtures supply further evidence of a section-assignment advantage within this test. They do not establish its transfer to a new live orchestra.

## Research landscape as of 13 December 2026

The search separated performance MIDI, instrument-aware events, actual notation and synthesis. No public ranking we located tests full-length concert audio against a complete reviewed orchestral print with exactly our declared criteria. That absence establishes no priority claim. Results below belong to their authors.

- [Berendes et al., TISMIR 2026, Table 5](https://doi.org/10.5334/tismir.343) report 71.1% for the BSD-trained model and 70.8% with MusicNet added on the broader Beethoven benchmark. That table uses 50 ms instrument-independent onset matching. They trained on a different resource and split. Our 59.84% on 13–20 is not an entry on that table. [Snapping Matters](https://arxiv.org/abs/2606.11903) uses a 500 ms BSED criterion on sequence-aligned labels in its cross-dataset study. The [unison study](https://pub.dega-akustik.de/DAGA_2026/files/upload/paper/117.pdf) shows why merging simultaneous copies can change results.
- [YourMT3+, Table 2](https://arxiv.org/abs/2407.04822) reports 81.79% pitch onset F1 for the pitch-shift-trained model on the nine-recording URMP test. The numerical coincidence with our 81.79% section score above is accidental. [The 2025 AMT challenge report](https://arxiv.org/abs/2603.27528) ranks MIROS at 0.5998 on its own synthesized material. [A recent lightweight model](https://doi.org/10.5334/tismir.300) also studies orchestra and chamber material under different conditions, including threshold selection.
- [MuScriptor, Table 2](https://arxiv.org/abs/2607.08168) reports PHENICX onset, frame and offset scores of 56.1, 74.6 and 32.6. Our corresponding numbers are higher, but we did not have that system’s per-file predictions for regrading. Its [weights](https://huggingface.co/MuScriptor/muscriptor-large) require a separate access agreement. Access was unavailable for a fresh local run. Its [current software](https://github.com/muscriptor/muscriptor#sheet-music) also exports scores and parts. The existence of our PDFs alone is not a first.
- [MIREX 2026 audio-to-score results](https://www.music-ir.org/mirex/wiki/2026%3AAudio-to-Score_Transcription_Results) give a best blind quartet MV2H of 0.9492 on the standard test and 0.6053 on additional composers. The [task description](https://music-ir.org/mirex/wiki/2026%3AAudio-to-Score_Transcription) describes synthesized quartet audio. The [evaluation code](https://github.com/Multimodal-Music-Research-Lab/MIREX2026-A2S) averages four musical scores without harmony. The results list 373 added excerpts while the repository describes generating 372. Use the actual evaluation manifest in any replication. [TUTTI](https://arxiv.org/abs/2609.00640) reports a five-component MV2H score of 95.6 on Quartets, with about 14.8 seconds per model input. [SheetSage-A2S](https://arxiv.org/abs/2608.06165) reports a 4.98% symbol error rate on Quartets. None measures our real [QuartSet](https://zenodo.org/records/17497288) excerpts or the Mahler printed events.
- [Rubato](https://arxiv.org/abs/2605.24291) evaluates piano using time stamps and normalized notation edit distances. An [October 2026 piano preprint](https://arxiv.org/abs/2610.29928) learns position within the bar jointly with notation. Its direct modeling of downbeat phase is especially pertinent to the failures here. [A Dual Evaluation for Music Transcription](https://arxiv.org/abs/2608.04511) also treats playback and score similarity as different objectives.
- Commercial reports deserve a separate category. [Klangio’s 2026 comparison](https://klang.io/blog/music-transcription-benchmark-2026/) reports 0.22 score F1 for the company on ten chosen BSED clips. Its test searches global shifts and scales on a 32nd-note grid. [Brasscribe](https://scribe.kalli.app/brasscribe/how-it-works/) describes a complete recording-to-band-score system and reports challenges with meter. [AudioClear’s December report](https://www.audioclear.app/blog/audioclear-aria-vs-songscription) includes only one URMP wind trio in its table. Vendor-selected subsets, closed products and their different scores preclude ranking them here.

## What synthesis contributes

Generating labeled training material, learning through reconstruction
and rendering competing transcriptions at inference are three different
uses of synthesis. The matched section results above use the existing
listeners. They do not measure the effect of the [joint search](joint.md).

- **Training examples.** [TUTTI](https://arxiv.org/abs/2609.00640) renders
  synthetic scores with expressive variations. The 2026 MIREX entries by
  [Lu et al.](https://futuremirex.com/portal/wp-content/uploads/2026/audio-to-score-transcription/Lu.pdf),
  [Cummins et al.](https://futuremirex.com/portal/wp-content/uploads/2026/audio-to-score-transcription/Cummins.pdf)
  and [Hidalgo-Centeno et al.](https://futuremirex.com/portal/wp-content/uploads/2026/audio-to-score-transcription/Hidalgo-Centeno.pdf)
  use rendered quartet data. Their descriptions do not report rendering
  alternative scores against the test recording to select edits.
- **Learning through reconstruction.** [Sumino et al.](https://boblsturm.github.io/aimusic2020/papers/CSMC__MuMe_2020_paper_31.pdf)
  used a differentiable piano renderer during training. [Shin et al.](https://arxiv.org/abs/2605.24193)
  show how an audio-to-score-to-audio representation can reconstruct well
  despite a systematic pitch shift.
- **Searching on a recording.** [David Lu’s 2006 thesis](https://urresearch.rochester.edu/institutionalPublicationPublicView.action?institutionalItemId=3137)
  compared synthesized candidate transcriptions with input audio. [Reis et al.](https://sharpmony.unex.es/doc/04775722.pdf)
  evolved notes and harmonic profiles together to limit false notes caused
  by timbre mismatch. [Berg-Kirkpatrick et al.](https://proceedings.neurips.cc/paper_files/paper/2014/hash/e51e118b28def0cabd5237b4e1fec499-Abstract.html)
  learned recording-specific spectral profiles and envelopes for piano.

In our earlier Beethoven experiment the waveform check lowered local
audio cost on all 32 takes and added only three matches under that
study’s written criterion. Whether fitting the player and room can
improve **written orchestral decisions** on new music remains open.

## The claim we would test next

Freeze all methods, select new orchestral works and halls by a public sampling rule and hold out all performances of each work. Run the same instrument vocabulary, exact onset tolerances, duration and unison policies for all systems. Have two musicians establish the same written reference, preserving disagreement and reporting coverage including silent bars. Score both the raw attacks and the exported sheets. Record correction time in rehearsal. Keep optional rosters and extra performances in separate comparisons.

The Amsterdam [36-bar Andante study](andante-reading.md) benefited from a grade-informed unit, timing from another performance and a sample rich in one bass figure. Its 55.93% exact written F1 cannot be treated as an orchestra-wide result. The [issued book](festival.md) gave only 2.48% pooled pitch-onset F1 in unadjusted elapsed quarters against a MIDI proxy. No current evidence justifies calling those parts ready for rehearsal.

## Reproduction on a local research checkout

The [aggregate file](../../benchmarks/frontier-results.json) includes the three systems’ per-group F1 values, pooled counts, intervals, PHENICX per-piece scores and seal digests. It can be inspected without downloading any recordings. For a real replay retain the [BSED candidate files](section-headroom.md), [chamber trial](chamber-transfer.md), both corresponding grade folders and the original local audio and model paths. Different trial names change the seals. These commands use the project environment on Linux, Bubblewrap and the `uv` package manager.

The 16 kHz PHENICX WAVs were built from archive SHA-256 `d179c5c8524912627aa38afb628a88d5bcb13bda98c04cec4e99e4cb529e2e06`. The project’s download uses [Zenodo 1289821](https://zenodo.org/records/1289821). Its four prepared labels reproduced the author’s published numbers. Keep the recordings, third-party code, checkpoints and MIDI local and respect each source’s terms.

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -c 'from experiments.fetch import phenicx; phenicx()'
mkdir -p runs/frontier/download/phenicx
cp -n data/phenicx/PHENICX.zip runs/frontier/download/phenicx/PHENICX-Anechoic.zip
uv pip install --target runs/frontier/scorer-env --no-deps mir_eval==0.8.2 decorator==5.2.1
```

Fetch only the published material needed for this comparison. The following Python block can be run with the project’s Hugging Face client.

```python
from huggingface_hub import snapshot_download

from scripts.frontier_peer import CHECKPOINT, TAG

snapshot_download(
    "kobimusic/dettato-benchmark",
    repo_type="dataset",
    revision="ba77769c335f8ebb04938fe9f50dc6d1590b4eb2",
    allow_patterns=["scripts/*.py", "results/*.json", "results/*.csv", "midi/phenicx/*.mid"],
    local_dir="runs/frontier/published",
    token=False,
)
snapshot_download(
    "mimbres/YourMT3",
    repo_type="space",
    revision=TAG,
    allow_patterns=[
        "amt/src/**/*.py",
        "amt/src/*.py",
        "app.py",
        "model_helper.py",
        str(CHECKPOINT),
    ],
    local_dir="runs/frontier/yourmt3",
    token=False,
)
```

Review those external scripts before execution. Build the public mixtures, install a separate set of dependencies for the independent reader and run fresh forecasts. None of these commands should install into the project’s frozen runtime.

```bash
f=runs/frontier
echo "4ade4cd005b5f691bd60cab0411d6315605905059a973dfc65a2830c2590c127  $f/published/scripts/build_sets.py" | sha256sum -c
python "$f/published/scripts/build_sets.py" "$f/download" "$f/sets" phenicx
uv pip install --target "$f/ymt-env" --no-deps transformers==4.45.1 huggingface-hub==0.26.5 \
  tokenizers==0.20.3 torchmetrics==1.5.2 lightning-utilities==0.11.9 pytorch-lightning==2.4.0 regex==2024.11.6
uv pip install --target "$f/ymt-env" requests==2.32.5 deprecated==1.2.18 wandb==0.19.11 aiohttp==3.12.15
python -m scripts.frontier_run --out outputs/frontier/replay-det
python -m scripts.frontier_peer_run --out outputs/frontier/replay-peer
```

Retain the two forecast seals emitted by these commands. Replace the placeholders below with those digests. The original grade script initially rejected the earlier chamber code after its score schema changed. Before scoring we switched that input check to verify the exact historical Git blobs at the revision the study recorded. No prediction changed.

```bash
export PYTHONPATH="$PWD/runs/frontier/scorer-env"
python -m scripts.frontier_grade DET_SEAL --forecast outputs/frontier/replay-det \
  --out outputs/frontier/replay-det-grade
python -m scripts.frontier_grade PEER_SEAL --arm yourmt3 --forecast outputs/frontier/replay-peer \
  --out outputs/frontier/replay-peer-grade
```

The [cross-check](../../scripts/frontier_check.py) and [public data exporter](../../scripts/frontier_summary.py) are intentionally pinned to the original two runs. They check the original grades rather than allowing a replacement to become the historical result.

```bash
python -m scripts.frontier_check --out outputs/frontier/recheck
python -m scripts.frontier_summary --out runs/frontier/reproduced.json
cmp runs/frontier/reproduced.json benchmarks/frontier-results.json
```
