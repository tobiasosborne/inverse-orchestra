# First predictions and model provenance

Freeze the audio, source files, weights and other permitted inputs before inference. Use a fresh run directory and write the first predictions there. Keep references inaccessible to inference. See the [evaluation protocol](../evaluation.md).

```python
from pathlib import Path

from experiments.provenance import begin_run, verify_run

root = Path.cwd()
directory = Path("outputs/provenance/example")
prediction = directory / "predictions" / "example.musicxml"
run = begin_run(
    root,
    directory,
    inputs=["data/example.wav", "orchestra/evidence.py", "weights/sections.npz"],
    outputs=[prediction],
    output_dirs=[prediction.parent],
    settings={"mode": "audio", "device": "cpu"},
)

# Run the decoder and finish writing all expected files.
seal_digest = run.seal()
print(seal_digest)

# In the grading process, supply the digest retained before releasing references.
verified_predictions = verify_run(root, directory, seal_digest)
```

All declared paths are relative to the repository root. Absolute paths inside the root are normalized when recorded. `freeze.json` contains sorted paths, SHA-256 digests, expected outputs and caller-supplied settings. `seal.json` binds it to the first predictions. Both records are published atomically and exclusively. The run directory can only be reserved once. Retain the seal digest independently before making references available to the grading process.

Declare every required prediction in `outputs` so a missing clip blocks sealing. An optional `output_dirs` entry covers every file recursively, including supplemental predictions. Nested files added after sealing also invalidate verification. A required failure record can name the clip and record the reason inference failed. The checker verifies bytes and the declared inventory. The caller is responsible for making the input list complete, waiting for inference to finish, and checking the predictions' format.

## Cache audio-derived arrays

Instantiate `AudioCache` once per producer configuration. Include the source files and weights used to build the arrays. Give the cache a schema and include settings that change the arrays, such as a sample rate or window length. Dependencies or runtime versions that affect the arrays can be recorded in the settings.

```python
from experiments.provenance.cache import AudioCache

cache = AudioCache(
    root,
    "runs/provenance/acoustics",
    source=["orchestra/listen.py"],
    weights=["weights/final0.ckpt"],
    schema="orchestral-candidates-v1",
    settings={"device": "cpu"},
)
key = cache.key("data/example.wav")
arrays = cache.load(key)
if arrays is None:
    arrays = compute_audio_arrays()
    cache.store(key, arrays)
```

The cache streams the audio hash once per key. A versioned bundle includes source, weights, settings, Python and NumPy. It checks the source and weight file identities again on access and refuses to continue when a dependency changes in place. Each NPZ contains the key and an integrity digest over the array names, shapes, types and bytes. This detects a corrupted payload even when the key survives. An independently retained run seal is still needed because someone with write access could replace both the data and the internal digest.

The quartet and orchestral readers take private snapshots when they need to decode the same source several times. The source must retain its digest through extraction before any new features are published. Retain the original recording digest separately from the evidence cache key. Mono recordings supply no additional stereo observations. Recreate cache objects when changing a producer or its settings.

## Reproduce the section weights

Run from the repository root with the BSED 01–10 candidate evidence and aligned training CSVs already available locally.

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.provenance_sections
```

The command calls `orchestra.train.fit` on four recorded takes of each of the ten training excerpts. It reads 40 candidate archives and 40 matching annotations, then records their hashes, the training sources, fit settings and model digests under `runs/provenance/sections-bsed-01-10/`. Choose a fresh local path with `--run-dir` for another fit. The deployed `weights/sections.npz` is read for comparison. The fit writes its own `refit.npz`.

The checked CPU refit used 11,492 candidates with 317 features and ran in 20.74 seconds with approximately 0.8 GB peak resident memory. All six arrays matched the deployment exactly, including their float32 dtypes and shapes. The archives themselves also had identical SHA-256 digests, `8a01ea283ca96eb3ccc16f59fc9aa389d739abc6073d8c7d7ea6616880b8ed32`. The fitted classifier has 190,734 learned parameters plus 634 normalization values.

Use `load_verified_sections(root, record_path, record_digest)` from `experiments.provenance.sections` in inference, with the independently retained training record digest. This opens the training record, the refitted model and the deployed model. It checks both archive digests and verifies the six array digests. The training annotations and aligned candidate archives are only opened by the refit and its training audit. The refit demonstrates that the deployed arrays can be reproduced from the recorded candidate evidence. The earlier generation of that evidence and earlier evaluations remain separate historical runs.
