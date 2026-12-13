# Evaluation protocol

**Judge the delivered score.** Score inference has to stand on its own even if the system can reconstruct the waveform closely. A separate listening test can diagnose why it failed.

See the [benchmark index](../benchmarks/README.md) for recent
full-movement, chamber and singer studies. The string and wind recipes
below describe the earlier specialist evaluations.

## Before the first run

1. Select the piece, performances, permitted inputs, acoustic models, code revision and score criteria. Record file hashes. Keep reference scores, timing annotations and isolated target stems outside the inference process.
2. Separate works, performers and recording sessions when measuring transfer. Different takes of the same piece test sensitivity to performance. They cannot establish generalization to new compositions.
3. Choose the system’s information budget. Report audio-only and roster-assisted runs separately. The roster is unordered and can include two violins. The string decoder has a bowed-string ensemble prior even in audio-only mode.
4. Save the original predictions and failures before releasing references. Freeze settings again when a new benchmark begins. Label all changes informed by grading as development results.

## What to report

| Layer | Tests |
| --- | --- |
| Acoustic | Pitch and onset F1, with and without instrument identity, at a stated tolerance. Count both players at a unison. |
| Written | Compare staff, spelled pitch, bar, rational offset and duration after joining sound-continuing ties. Check the measure grid, key, rests and grace attachments separately. |
| Editorial | Count dynamics, hairpin starts, articulation and slur endpoints. Discuss ambiguous boundaries and audible differences from the source edition. |
| Playback | Re-read MusicXML and MIDI. Undo transpositions, check pitched events and bar lengths, and inspect printed pages. |
| Reconstruction | Compare normalized sample and spectral errors. State whether measured phase, performance timing or recording-specific gains are reused. |

The historical [orchestral score](research/mahler.md) uses fractions within a measure and an onset tolerance. Its F1 is not interchangeable with exact chamber-score agreement.

## String excerpts

The [manifest](../benchmarks/quartset.json) records the source archive, excerpts and checksums. The following commands run the **current** code on the historical examples. A new run cannot recreate their former blind status.

```bash
python -m scripts.fetch models
python -m scripts.strings_round freeze
python -m scripts.strings_round predict
python -m scripts.strings_round references
python -m scripts.strings_grade
```

Use a fresh checkout for a new round. The stages refuse to overwrite a freeze or run first-pass inference when references are present. The prediction stage fetches audio and invokes the frozen sources separately for each input and mode. The reference stage checks the saved hashes first. The grader expects monophonic Humdrum spines of the type used by the selected excerpts.

For named development editions and a local comparison page, run `python -m scripts.strings_revised` and `python -m scripts.strings_listen` after the round. The [string report](research/strings.md) distinguishes the original failures from later results.

## Wind chorales

Extract the [ChoraleBricks v1.0.1 archive](https://doi.org/10.5281/zenodo.15463260) under `runs/candidate/` so its `01_AudioAndAnnotations/` directory is directly inside that folder. The bank takes isolated notes from two other pieces. The mixing script creates the Bach input and the comparison mixes. Grading references are staged in a separate step.

```bash
python -m scripts.fetch models
python -m scripts.chorale_bank
python -m scripts.chorale_eval prepare
python -m scripts.chorale_eval infer
python -m scripts.wind_book
python -m scripts.chorale_eval references
python -m scripts.chorale_eval grade
python -m scripts.wind_check
```

The [wind report](research/wind.md) describes the two ensembles per transfer piece and the editorial differences. For a separate Telemann study use `python -m scripts.wind_study prepare`, then repeat with `infer` and `grade`.

## Reporting a result

Include the manifest, Git commit, device, model digests, split, settings, aggregate counts and failures. Describe reference-assisted decisions. Keep audio, checkpoints, raw predictions, reference notes and local research bundles out of Git. Share source links and reproduction commands instead.

## Verifying a result after the software changes

Keep the published SHA-256 separately from the local output. Use the
original run path relative to the repository. For example, check the
[Amsterdam Scherzo receipt](../benchmarks/festival-receipts.json) with
the complete acquisition and output directories available.

```bash
python -m scripts.verify_study outputs/festival/first/3 \
  f7890c358b3fd06b57cb7ee1af7eb8a2860343ea640e38afbe3a16297af82d77 --archived
```

By default the command checks every recorded byte against the current
tree. With `--archived`, an earlier Python source module can be read
from the exact commit in the freeze. For older protocols that recorded
file hashes but omitted the commit, supply the independently recorded
forty-character commit with `--revision`. It cannot override a revision
in the receipt. Each module must still match its original digest.
The verifier never executes historical code. All external assets,
acoustic observations, input recordings and issued files still need
their original bytes.

This checks the recorded artifacts. Reproducing a complete inference
also requires the original runtime, permitted source data, settings and
release-specific code. Use the original commit for that experiment.
A failed attempt remains a failure after another study succeeds.
