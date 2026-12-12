#!/usr/bin/env bash
# Run from the project root inside the environment described in docs/research/joint.md.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p outputs/joint runs/joint
python -m scripts.fetch models mahler bsed
python -m orchestra.listen data/mahler/{1..5}.mp3 -o runs/mahler
python -m orchestra.listen data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz/BSED-??_[1-4]_*.wav -o runs/bsed
if [[ ! -f weights/sections.npz ]]; then python -m orchestra.train; fi
if [[ ! -f runs/inverse/instruments.npz ]]; then
    python -m experiments.fetch --phenicx
    python -m inverse.instruments
fi
python -m joint.observations dev test mahler
python -m joint.engine dev
python -m joint.engine test
python -m joint.grade dev test
python -m joint.engine mahler
python -m joint.marginal
python -m joint.publish
python -m joint.audit
python -m joint.check_audio
python -m joint.examples
python -m joint.report
python -m pytest -q
