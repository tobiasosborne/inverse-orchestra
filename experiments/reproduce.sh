#!/usr/bin/env bash
# Run from the project root using the Python environment described in docs/research/simulation.md.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
mkdir -p outputs/research runs/explore
python -m scripts.fetch models mahler bsed
python -m experiments.fetch --phenicx
python -m orchestra.listen data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz/BSED-??_[1-4]_*.wav -o runs/bsed
if [[ ! -f weights/sections.npz ]]; then python -m orchestra.train; fi
python -m orchestra.listen data/mahler/{1..5}.mp3 -o runs/mahler
python -m experiments.bounds
python -m experiments.bank
python -m experiments.simulator
python -m experiments.probe
python -m experiments.external
python -m experiments.repeat
python -m experiments.fusion
python -m experiments.evaluate
python -m experiments.calibrate
python -m experiments.tuning_stats
python -m experiments.single
python -m experiments.prior
python -m experiments.rhythm
python -m experiments.mahler
python -m experiments.mahler_eval
python -m experiments.players
python -m experiments.rerank
python -m experiments.uncertainty
python -m experiments.trace
python -m pytest -q
