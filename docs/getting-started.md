# Getting started

Run commands from the repository root. Python 3.12 on Linux is the tested environment. Run [the CPU demo and tests](../README.md#try-a-one-note-experiment) first if you only want to explore the score search.

## Transcribe a recording

The [local score workbench](workbench.md) publishes a complete orchestral
or chamber draft with the appropriate fitted models. Use `python -m
symphony doctor` to check the current installation. The setup below
prepares the common acoustic checkpoints. Additional fitted readers,
the timbre bank and Poppler are required for full workbench publication.
The individual research entry points below remain available for
reproducing earlier experiments.

Use a fresh virtual environment. The following example uses CPU wheels. A matching CUDA build of PyTorch and torchaudio 2.9.1 can replace the CPU install on a suitable GPU.

```bash
sudo apt-get install g++ make libfftw3-dev libfluidsynth3 libsndfile1 python3-venv \
    curl unzip fonts-ebgaramond fonts-lato ghostscript poppler-utils ffmpeg
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchaudio==2.9.1
python -m pip install -r experiments/research-requirements.txt
python -m scripts.fetch models
```

The [model fetcher](../scripts/fetch.py) verifies the files against [the pinned digests](../scripts/models.sha256). It writes to `weights/`. The LilyPond Python package provides the engraver. The publisher loads EB Garamond and Lato from the standard Debian font directories. Listening comparisons also use FFmpeg, Poppler and the TimGM6mb SoundFont.

Once the [profile-specific local fits](workbench.md) are ready, check
the setup and create a fresh study from your own recording.

```bash
python -m symphony doctor
python -m symphony transcribe local/take.wav --out outputs/my-study
```

Open `outputs/my-study/study/desk/index.html`. The conductor score, parts
and editable files are under `study/edition/` inside the project.

### Earlier specialist readers

These research commands reproduce separate violin, string or wind
workflows. Choose the appropriate reader and a fresh output directory.

```bash
# Violin and piano, with a grand staff and separate performance MIDI
python -m scripts.duet_draft local/duet.wav --out outputs/duet-example

# Up to four mostly monophonic string players
python -m strings.transcribe local/take.wav -o outputs/strings-example

# The same specialist with a known lineup in arbitrary order
python -m strings.transcribe local/take.wav -o outputs/strings-roster \
    --players Viola Violin Cello Violin

# A wind chorale with one distinct instrument per line
python -m edition.publish local/winds.wav -o outputs/winds-example \
    --players Trombone Oboe Horn Clarinet
```

The [duet reader](research/duet-cross.md) accepts audio without a score, tempo, key or bar labels. Native grouping uses the fetched acoustic models. The optional `--detector fusion` requires the [duet models](research/duet.md#reproduce) and [boundary fit](research/reattack.md) trained locally. Open `score.pdf` to inspect the draft. Edit `score.musicxml` or audition the written timing in `playback.mid`. The less quantized `performance.mid` keeps the acoustic attack times. With locally fitted instruments, [let the players perform the recovered score](research/duet-cross.md#audition-the-recovered-music). A structural check cannot tell whether the opening beat or the bar length is correct.

The string and wind publishers write a concert score, instrumental parts, MusicXML, MIDI and a decision record. The string command can also write a phase-informed harmonic reconstruction and its residual. Use `--no-sound` to skip this step. The short-form engraver aims to fit one page per part. For orchestral excerpts use the workflow below.

## Transcribe a chamber group

The [chamber build and usage guide](research/chamber.md) covers a single recording with up to six estimated players. It includes a local training recipe and a standalone transcription command. Run the recipe first. The reader can work without a performer list, or take repeated player names.

```bash
python -m scripts.chamber_transcribe my-recording.wav --out outputs/my-chamber-study
python -m scripts.chamber_transcribe duet.wav --out outputs/my-duet-study --player flute --player clarinet
```

Open the conductor score in `edition/conductor.pdf` inside the chosen folder. Check the alternative meters in `report.json`. The output is a study draft requiring review.

## Prepare the orchestral models

The section classifier is trained locally. The repository excludes both the fitted weights and training recordings. Review the [resource terms](resources.md) before downloading the Beethoven Symphony Excerpt Dataset.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.fetch bsed
python -m orchestra.listen data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz/BSED-??_[1-4]_*.wav -o runs/bsed
python -m orchestra.train
python -m orchestra.transcribe local/orchestra.wav -o outputs/orchestra-example
python -m scripts.validate outputs/orchestra-example
```

The [joint search](../joint/transcribe.py) additionally needs instrument profiles built with FluidSynth, TimGM6mb, FluidR3 and PHENICX. Install the system TimGM6mb bank before running these commands. On Debian the package is `timgm6mb-soundfont`.

```bash
python -m experiments.fetch --phenicx
python -m inverse.instruments
python -m joint.transcribe local/orchestra.wav -o outputs/joint-example
```

The full experiments use much more storage and compute. Inspect each runner before starting it. The inverse runner also processes external music previews. Run the individual modules if you want to limit the scope.

| Experiment | Runner |
| --- | --- |
| Synthetic training and instrument ablations | `bash experiments/reproduce.sh` |
| Performance fitting and recording chain | `bash inverse/reproduce.sh` |
| Score edits inside the render loop | `bash joint/reproduce.sh` |

## Local directories

| Path | What goes there |
| --- | --- |
| `local/` | Your input recordings |
| `data/` | Downloaded datasets and banks |
| `weights/` | Pretrained and locally fitted parameters |
| `runs/` | Acoustic caches, intermediate arrays, compiled solvers and logs |
| `outputs/` | Editions, comparisons, grading reports and local archives |

These directories are ignored. Some scripts reuse files keyed by the recording hash. Use a new cache directory when the model, settings or analysis code changes. See [evaluation](evaluation.md) for reproduction of the quartet studies.
