# Live-chamber clock transfer preparation

The [fixed protocol](../../benchmarks/chamber-live.md) selects nine complete MusicNet recordings. All three works are wind quintets by Giuseppe Maria Cambini. The metadata gives about 43 minutes of music, recorded by Soni Ventorum Wind Quintet. The current inventory was prepared from catalogue metadata alone. No target audio, alignment payload, MIDI or printed score has been opened.

## Sources and eligibility

| Source | Finding from the catalogue or terms | Role |
| --- | --- | --- |
| [MusicNet v1](https://zenodo.org/records/5120004) | John Thickstun, Zaid Harchaoui and Sham M. Kakade publish aligned labels, a catalogue and the source MIDI archive. The deposit declares CC BY 4.0. The official main archive is about 11.1 GB. | Primary panel and reference archive. |
| [Pinned MusicNet mirror](https://huggingface.co/datasets/DreamyWanderer/MusicNet/tree/15078b3037afe83bdcacb9cea14232e4debffd2b) | Nine individual WAVs totaling 455,459,850 bytes and nine separately addressable CSVs. The inventory pins the LFS SHA-256 for each WAV and the Git blob ID and size for each CSV. | Selective acquisition. |
| [Oliver Seely's catalogue](https://www2.csudh.edu/oliver/clarmusi/clarmusi.htm) | Lists a full score and separate movement MIDI links for all three works. The MusicNet catalogue credits Seely as its MIDI transcriber for these rows. | Independent metadata support. Exact file, repeat and edition correspondence require grade-side checks. |
| [International Double Reed Society score catalogue](https://www.idrs.org/scores/Lehrer2/Cambini/Introduction_Cambini.html) | Charles-David Lehrer's digital edition is made from early sources. Its public catalogue lists source scores and parts. The catalogued digital engraving format is Finale. | Potential native-bar witness after seal and rights review. A verified MusicXML equivalent is still needed for automatic native grading. |
| [TRIOS](https://zenodo.org/records/6797837) | Public score-aligned real-instrument trio data under an attribution, noncommercial and share-alike licence. The 2012 release is a small excerpt corpus. | Excluded from the complete-movement panel. |
| [SOLID](https://huggingface.co/datasets/solid-audio/orchestral-stems-score-aligned) | Provides aligned chamber MusicXML and audio on its evaluation subset. Access requires a form and acceptance of a time-limited evaluation licence. | Excluded under the public, no-acceptance requirement. |

MusicNet also catalogs the four movements of Beethoven's Wind Octet and movements from Mozart's Clarinet Quintet. They are possible separately planned reserves, with the same grouper-exposure concern. Beethoven's octet shares the credited ensemble. They do not enter this panel or substitute for failures. The MusicNet release notes that recording sources have their own rights and credits. The study keeps WAVs, annotations and scores local and uses source links and aggregate results in public reports. [MusicNet release and credits](https://zenodo.org/records/5120004)

## Exposure audit

The earlier [MusicNet violin/piano transfer](../../benchmarks/external-duet.md) uses Beethoven accompanied violin works. The [solo violin study](../../benchmarks/phrase.md) uses three Bach works. The [piano transfer](../../benchmarks/hammer-transfer.md) and [piano tuning study](../../benchmarks/piano-tuning.md) select solo piano. The [adaptation study](../../benchmarks/adaptation.md) uses string quartet material and MusicNet reference labels only where canonically associated with quartet audio. The [quartet clock study](../../benchmarks/quartet_clock.md) selects other scores, and the [denominator study](../../benchmarks/denomination.md) uses OpenScore Lieder and string quartets. The current three works are outside those selection pools. The cached OpenScore catalogue trees and the [URMP catalogue](../../benchmarks/urmp.json) contain no Cambini entry. The local ranker has used the [URMP chamber panel](chamber-transfer.md), which has different works and recordings. This establishes project-level work separation.

The Dettato transcriber card describes synthetic training recordings with solo instrument audio from URMP. Its repairer card describes internal synthetic training. Neither lists MusicNet. Beat This describes its corpus list, which does not name MusicNet as a corpus. No complete verification of every original recording or duplicate in upstream training is available. The Dettato grouper does name MusicNet. Because the nine Cambini recordings are in MusicNet's standard training archive, corpus-level grouper exposure is known. The ungrouped primary uses only the repaired notes before the grouper and does not use group embeddings, probabilities, track output or a supplied roster. The grouped arms remain informative as a comparison of clocks conditional on exposed acoustic grouping. [Dettato transcriber](https://huggingface.co/kobimusic/dettato/raw/main/README.md) · [Dettato repairer](https://huggingface.co/kobimusic/dettato-evidence#training-data) · [Dettato grouper](https://huggingface.co/kobimusic/dettato-grouper#training-data) · [Beat This training release](https://zenodo.org/records/13922116)

## What the archive can verify

The top-level MusicNet MIDI archive is 2,601,302 bytes and has a publisher MD5 in the inventory. Zenodo's preview reports that it cannot display this archive's members. The movement-level paths, presence of time signatures and correspondence to the nine aligned labels remain to be checked after reference release. Public score listings establish that a native-bar witness exists in principle. They do not establish that its engraving, repeat order or sound-continuing ties match the aligned performance. No bar, key or notation information has entered inference or this preparation report. [Publisher archive listing](https://zenodo.org/records/5120004) · [Score catalogue](https://www.idrs.org/scores/Lehrer2/Cambini/Introduction_Cambini.html)

The grader distinguishes raw symbolic MIDI gate lengths from nominal written duration names. It checks the source MIDI independently for agreement with the declared note-on quarter and each interpretation of `end_beat`. It preserves ambiguous MIDI releases as missing spans, unique tick origins and explicitly declared meters. Fully reconciled metadata can support a nominal MIDI grid. A separately reviewed, fully reconciled MusicXML score can support literal written bars. Printed values remain unavailable wherever that check fails or the independent score is missing. This does not reduce the primary CSV denominator.

## Reproducing the trial

Run the catalogue verification from the repository root. It requests metadata only. The round runner freezes the exact source, model and settings files for a fresh ignored run inside the checkout. The listening worker receives one private audio snapshot and a roster value. The ungrouped worker uses the detector and repairer and has no grouping weights in its workspace. [Round runner](../../scripts/live_round.py) · [Isolated listening worker](../../scripts/live_listen.py)

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN=outputs/chamber-live/first
python -m scripts.live_catalogue
python -m scripts.live_round freeze --out "$RUN" --device cuda
```

After the study owner releases audio, use the digest printed by `freeze` as `FREEZE_DIGEST`. The acquisition command verifies and names the WAVs by SHA-256. It writes one anonymous input map per mode. Withheld and ungrouped maps have null roster values. The `read` command runs the original and ranked clocks for each input and preserves the first attempts. Save the printed `Forecast seal` as `PREDICTION_DIGEST` outside the prediction tree.

```bash
python -m scripts.live_round acquire --out "$RUN" --digest "$FREEZE_DIGEST"
python -m scripts.live_round read --out "$RUN" --digest "$FREEZE_DIGEST"
python -m scripts.live_round verify --out "$RUN" --digest "$PREDICTION_DIGEST"
```

For each input SHA, the worker writes `predictions/<sha>/<mode>/attacks.json`, `original.json` and `ranked.json`. The shared attacks file contains an array of serialized `symphony.score.Attack` values or an object with an `attacks` array. Use the fixed dummy chair for the ungrouped arm. A successful clock record has `attacks_sha256`, a relative `musicxml` path inside its mode directory, and `part_map` mapping the MusicXML IDs to section and desk. It may include a `clock` from `Clock.as_dict()`. A failed attempt carries the same attack hash and `failure`. The runner seals the first exports together. Keep the forecast digest outside the prediction tree.

After the study owner releases the references, verify the prediction seal again at acquisition and grading. The default report uses the aligned CSV. The independent reviewer can supply a map of identified recording IDs to MIDI archive members with `--midi-members`. The `--native-scores` JSON maps an ID to a local `path`, explicit `part_map` and optional `concert_pitch` flag. Unavailable score files reduce only the optional bar coverage. Keep the report, reference files and acquisition hashes local.

```bash
python -m scripts.live_acquire references "$RUN" --digest "$PREDICTION_DIGEST"
python -m scripts.live_grade "$RUN" "$RUN/grading/results.json" --digest "$PREDICTION_DIGEST"
python -m pytest -q tests/test_live_acquire.py tests/test_live_grader.py
```

The historical run uses CUDA. Replace `--device cuda` with `--device cpu`
at freeze time for a separate CPU trial. The installed models, package
versions, hardware and floating point paths can affect predictions.
The runner also archives the verified catalogue statistics during the
freeze. On a failed preflight the first prediction has not begun. After
a hard interruption, `python -m scripts.live_round seal-partial --out "$RUN" --digest "$FREEZE_DIGEST"`
only records missing arms as failures and seals what the worker produced.
It refuses a live, unstarted or previously sealed run. No retry or model
selection takes place.
