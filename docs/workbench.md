# Local score workbench

The workbench reads one local audio file, seals its first score, and publishes an editable and printable study. The full study includes a stereo synthesis of the written score and a browser desk that follows the conductor PDF.

## Check the local setup

Run from the checkout with the project's Python environment. The input file and output folder can be anywhere on the local filesystem.

```bash
python -m symphony doctor
python -m symphony doctor --profile chamber
```

The default profile is `orchestra` and the default device is CPU. `doctor --device cuda` also checks the CUDA runtime. Use `doctor --export-only` to check the reader and its model files while skipping the PDF and audio presentation requirements. The command reports missing dependencies and local model files and verifies the pinned acoustic checkpoint fingerprints.

- Use Python 3.12, matching PyTorch and torchaudio builds for your device, and the repository's `experiments/research-requirements.txt`. The current [getting-started guide](getting-started.md) lists the system and Python dependencies.
- Provide the acoustic checkpoints listed in [scripts/models.sha256](../scripts/models.sha256). The repository's explicit model setup command is `python -m scripts.fetch models`. The workbench keeps the detector on the verified local copies.
- Orchestra uses the current integrated reader's pinned section and polyphony fits. `doctor` lists the missing paths under `runs/provenance/sections-bsed-01-10`, `runs/sections/fit`, and `runs/polyphony/fit`. These fits are local artifacts, with preparation described in the [section provenance guide](research/provenance.md) and [polyphony study](research/polyphony.md). Use fits compatible with the receipts pinned by this checkout.
- Chamber uses `runs/chamber/fit/reader.npz` and the matching `runs/library/bank.npz`. Follow the [chamber fit recipe](research/chamber.md#build-the-local-models). For a separately retained chamber fit, supply `--model PATH --model-sha256 SHA256` to the doctor and transcription commands.
- Full publication uses the LilyPond wheel, the local instrument bank, and Poppler's `pdftotext` and `pdftocairo`. Use the [library build](research/library.md) for the bank. Poppler utilities are packaged as `poppler-utils` on Debian and Ubuntu.

Setup, asset acquisition and model training are explicit steps. The workbench consumes existing assets and reports any missing requirement.

### Preparing orchestral fits

1. Build the [instrument bank](research/library.md#listen-and-replay) from
   authorized source recordings. Follow the [section provenance recipe](research/provenance.md)
   to prepare the original section prior.
2. Run `python -m scripts.sections_audio --bsed` and
   `python -m scripts.sections_fit --section-record HASH`, using the actual
   training-record digest from the prior stage. Retain the loader digest.
3. Follow the [polyphony fitting sequence](research/polyphony.md#reproduce).
   Keep trained artifacts outside Git. A new fit can give different
   fingerprints. The reader checks the assets associated with the local
   experiment. A bare source checkout is sufficient for the one-note
   demonstration and synthetic tests.
4. Check `python -m symphony doctor --device cuda` or the corresponding
   CPU command. A malformed checkpoint list produces a diagnostic with
   the line number. Keep the two-column checksum list unannotated so the
   acoustic loader can read it.

The command-line workflow is designed for one process per independent
study. Programmatic workbench calls serialize the stages that need the
legacy working directory and restore thread settings, environment and
random state after reading. Other code in the same process can still
observe temporary environment changes. Run independent processes for
parallel use.

## Transcribe

```bash
python -m symphony transcribe "/path/to/recording.wav" --out outputs/my-study \
  --title "Study from a recording" --composer "Optional credit"

python -m symphony transcribe "/path/to/chamber.wav" --out outputs/my-chamber-study \
  --profile chamber --player violin --player violin --player viola --player cello
```

Use a fresh output directory. PCM WAV and FLAC are suitable inputs. Omit `--player` for the audio-only chamber reader. Repeated player names represent different players. The orchestra profile uses the integrated audio-only reading. `--device cuda` selects CUDA and `--workers` sets the workbench's thread or worker count in stages that expose that setting. The acoustic listener has its own threading policy. Short files can still take several minutes on CPU.

The reader sees a temporary byte-identical copy named `recording` with the original extension, placed under `runs/workbench`. The first receipt keeps the audio digest and technical dimensions. Display titles and credits go to the publisher after the ledger is sealed. A complete matching acoustic cache can be checked and reused in read-only mode. New intermediate caches belong to the temporary run.

| Output | What to open |
| --- | --- |
| `prediction/ledger.json` | First written prediction and selected acoustic evidence |
| `prediction/receipt.json` | SHA-256, reader settings, source and model fingerprints |
| `prediction/analysis.json` | Reader decisions, alternatives, and placement diagnostics |
| `study/edition/conductor.pdf` and `study/edition/parts/` | Printed conductor score and player parts |
| `study/edition/concert.musicxml` and `written.musicxml` | Editable concert and written scores |
| `study/edition/score.mid` and `playback.mid` | Written timing and selected acoustic timing |
| `study/readback/mix.wav` | Stereo synthesis following the written score |
| `study/desk/index.html` | Offline listening and measure navigation |

Open the desk directly from disk. Keep its surrounding `study` folders together. All printed locations and listening cues describe the recovered draft.

## Publish again from the sealed score

```bash
python -m symphony transcribe "/path/to/recording.wav" --out outputs/quick-study --export-only
python -m symphony publish outputs/quick-study

python -m symphony publish outputs/my-study --out outputs/my-study/reissue \
  --title "New cover" --expect-ledger SHA256
```

`--export-only` creates `exports/edition` with MusicXML and MIDI. The full output goes to `study/`. The command prints the first ledger digest before engraving or rendering. If presentation fails, rerun `publish` after correcting the reported problem. An existing complete presentation stays available and a reissue uses a fresh directory. `--expect-ledger` verifies a digest retained separately. The sealed prediction directory supplies the same ledger in each case.

Store the displayed SHA-256 outside the project. Without
`--expect-ledger` the publisher checks the local receipt against its
files. A coordinated edit of the files and receipt can pass that
check. The receipt also records Git HEAD and a `source_dirty` flag for
the code directories and dependency files. A null value means Git
could not establish that status. This workbench does not freeze the
full runtime used by the controlled concert studies.

If inference fails before it produces a score, the project contains `failure.json`. Use a new project for another reading.

## Compare an editorial alternative

Use the first ledger as the fixed acoustic observation. No audio read,
pitch detector or reference is needed for this step. Select a fresh
destination and one or more changes. For example, try a conductor delay
estimate together with a different duration treatment.

```bash
python -m symphony revise outputs/my-study --out outputs/my-study/rhythm \
  --rhythm phase-lengths
```

Open `rhythm/desk/index.html` under that project to inspect the score
and hear its readback. The alternative goes in `candidate.json` beside
the new `edition`. The `changes.json` file pairs each changed event with
its original attack index, time in the bar, length, voice, detached flag
and concert spelling. It lists changed bars and newly placed or newly
unwritten attacks. The report binds the original and alternative
ledgers by SHA-256. Use `--expect-ledger` with the original digest for
an independent check. Use `--export-only` for MusicXML and MIDI.

| Choice | Effect |
| --- | --- |
| `--unit shorter` or `--unit longer` | Halve or double the written values while keeping physical bar times. Place the same performance observations again on the resulting grid. |
| `--unit regroup` | Try an equivalent-duration signature from the supported pairs, such as 3/4 and 6/8. Other meters retain their label. |
| `--rhythm lengths` | Reconsider written stops on the original onsets. |
| `--rhythm triplets` | Consider a ternary run separately on each desk. |
| `--rhythm phase` or `phase-lengths` | First estimate local displacement of the ensemble pulse to guide triplet selection. The second choice also revises note values. |
| `--spelling keys`, `letters` or `both` | Apply an independently fitted key path, explicit concert spellings or both. This requires the [local spelling model](research/orthography.md). |

All unselected choices retain the original treatment. Local rhythm and
spelling edits retain the written event set. Changing unit runs the
placement search again and may change which attacks fit. A clipped
final measure or a scale outside the grid is unsupported for rescaling.
The investigations that motivated these choices used previously examined
material. Review the effects on a new recording before relying on them.

### Score versions

The original format retains its exact serialized bytes when no
pitch names are stored. Adding explicit names emits
`inverse-orchestra/symphony-2`, which older readers reject. Each name
must agree with the sounding MIDI pitch. The head of a tie determines
its spelling, including over key changes. Transposition normally keeps
the intended letter interval. If that would require more than a double
accidental the player part receives an equivalent spelling. The
MusicXML writer supports octaves 0–9. Unpitched percussion has no
letter name.

## Integration check

The local check used the first 16 seconds of the original synthetic miniature `outputs/colours/aubade/measured.wav`. Both profiles read copies outside the repository. The test supplied no roster or score. Credits appeared only in the published files. The two profiles ran with CUDA and each reached 4.70 GiB of reserved CUDA allocator memory.

| Profile | Sealed attacks | Measures | Parts | Printed score | Stereo readback |
| --- | ---: | ---: | ---: | --- | ---: |
| Chamber | 89 | 17 | 5 | A4 | 18.82 s |
| Integrated orchestra | 63 | 8 | 8 | A3 | 18.71 s |

Both editions passed the independent export audits. The WAVs have two distinct channels at 24 kHz. Offline Chromium played both generated desks with local assets. The integrated run sealed its score before its test harness hit a subprocess startup error during readback. `python -m symphony publish` then completed the study from the same digest in 6.2 seconds. A separate CPU run on the full 35-second miniature was interrupted after the primary acoustic pass. These checks cover the workbench's handling of the draft and its artifacts.

## Standalone listening guide

The [field guide](field-guide.html) can be opened as a single file in
a current desktop or mobile browser. It includes a two-player example,
sound experiments, a scoring calculator, study summaries and a glossary.
The article and teaching tones need no internet access. Technical links
open the corresponding publications or source repository.

With the local research studies present, build the listening edition.

```bash
python -m scripts.field_guide
```

Open `outputs/guide/Inverse-Orchestra.html`. This file alone contains
the entire guide, 21 encoded audio excerpts and three zoomable score
pages. The [builder](../scripts/field_guide.py) reads the oboe performance,
Night Ferry transitions, visiting orchestra, Andante example, The Tern
MIDI renderings and the two neutral score readbacks. It checks the
decoded length, level and fidelity of every MP3 excerpt. For listening
it applies short fades and adjusts average levels. These presentation
copies never enter scoring.

Keep the listening edition local. It contains third-party research
material, including a noncommercial concert excerpt. Only the source
edition, builder and asset-free tests belong in the repository.
