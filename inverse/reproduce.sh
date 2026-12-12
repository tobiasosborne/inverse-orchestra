#!/usr/bin/env bash
# Run from the project root after installing the dependencies in docs/research/inverse.md.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
mkdir -p runs/inverse outputs/resynthesis
python -m scripts.fetch models mahler bsed
python -m experiments.fetch --phenicx
python -m orchestra.listen data/mahler/{1..5}.mp3 -o runs/mahler
python -m orchestra.listen data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz/BSED-??_[1-4]_*.wav -o runs/bsed
if [[ ! -f weights/sections.npz ]]; then python -m orchestra.train; fi
python -m inverse.instruments
python -m inverse.analysis
python -m inverse.run
python -m inverse.detail
python -m inverse.pursuit
python -m inverse.master
python -m inverse.replay --verify
python -m inverse.concert
python -m inverse.concert --replay
python -m inverse.publish
python -m inverse.check
python -m inverse.benchmark
python -m inverse.test_detail
python -m inverse.transfer
python -m inverse.tracks
python -m inverse.mix
python -m inverse.recovery
python -m inverse.assets
python -m inverse.report
python -m pytest -q
