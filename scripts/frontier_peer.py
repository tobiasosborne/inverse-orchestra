"""Run the authors' YourMT3+ noPS demo code without the web UI in a read-only sandbox."""

import copy
import os
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile

from experiments.provenance import _atomic_file, _write_record, file_sha256

from .frontier_listen import write_pitch_midi

SOURCE = Path("vendor/yourmt3")
TAG = "5e66c1ea173a8186e0d20432b841d3180cc015b5"
EXP = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
CHECKPOINT = Path("amt/logs/2024") / EXP / "checkpoints/last.ckpt"
EXPECTED = "ae38e415c79efd5592dcb9b658cdb99ddb11d4c4e1eaa364cab04a052473fc25"


def model_at(device):
    os.environ.setdefault("USER", "reader")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor")
    import torch

    if file_sha256(SOURCE / CHECKPOINT) != EXPECTED:
        raise ValueError("YourMT3 checkpoint differs from the authors' release")
    os.environ.update(
        WANDB_MODE="disabled",
        WANDB_DISABLED="true",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
    )
    sys.path[:0] = [
        str(SOURCE.absolute()),
        str((SOURCE / "amt/src").absolute()),
        str(Path("vendor/ymt-env").absolute()),
        str(Path("vendor/scorer-env").absolute()),
    ]
    import model_helper
    from model.init_train import default_shared_cfg

    # Published noPS configuration from the demo, with training and logging omitted.
    flags = (
        "-p 2024 -tk mc13_full_plus_256 -dec multi-t5 -nl 26 -enc perceiver-tf "
        "-sqr 1 -ff moe -wf 4 -nmoe 8 -kmoe 2 -act silu -epe rope -rp 1 "
        "-ac spec -hop 300 -atc 1 -pr 16"
    )
    args = [EXP + "@last.ckpt", *flags.split()]

    def offline(args, stage):
        if stage != "test":
            raise ValueError("Inference only")
        args.exp_id = EXP
        return (
            None,
            None,
            {"last_ckpt_path": str(SOURCE / CHECKPOINT), "lightning_dir": "/tmp/results"},
            copy.deepcopy(default_shared_cfg),
        )

    # Inert holders for unused training metadata. Only numeric tensors in
    # state_dict are consumed. Do not execute objects serialized by the trainer.
    names = (
        "utils.tokenizer.NoteEventTokenizer",
        "utils.event_codec.FastCodec",
        "utils.note_event_dataclasses.Event",
        "utils.note_event_dataclasses.EventRange",
        "utils.task_manager.TaskManager",
    )
    allowed = [(type(v.split(".")[-1], (), {}), v) for v in names]
    allowed.extend(
        [
            np.ndarray,
            np.dtype,
            (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            *(
                type(np.dtype(s))
                for s in (
                    "int8",
                    "int16",
                    "int32",
                    "int64",
                    "float16",
                    "float32",
                    "float64",
                    "bool",
                )
            ),
        ]
    )
    torch.manual_seed(401)
    torch.set_num_threads(3)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.35)
    loaded = []
    original = torch.nn.Module.load_state_dict

    def load(module, *a, **kw):
        report = original(module, *a, **kw)
        if isinstance(module, model_helper.YourMT3):
            loaded.append(report)
        return report

    with (
        torch.serialization.safe_globals(allowed),
        patch.object(model_helper, "initialize_trainer", offline),
        patch.object(torch.nn.Module, "load_state_dict", load),
    ):
        net = model_helper.load_model_checkpoint(args=args, device="cpu")
    if len(loaded) != 1 or loaded[0].missing_keys or loaded[0].unexpected_keys:
        raise ValueError(f"Mismatch when loading parameters {loaded}")
    return model_helper, net.to(device)


def read(helper, net, path):
    import torch

    def load_audio(uri):
        data, rate = soundfile.read(uri, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), rate

    # Keep the model's fine programs before the demo collapses violin, viola
    # and cello into a single string patch. Also let the demo write its MIDI.
    answer = []
    original = helper.write_model_output_as_midi

    def capture(notes, out, title, vocab):
        for note in notes:
            if not note.is_drum:
                answer.append([note.onset, note.offset, note.pitch, note.program])
        return original(notes, out, title, vocab)

    with (
        patch.object(helper.torchaudio, "load", load_audio),
        patch.object(helper, "write_model_output_as_midi", capture),
        torch.inference_mode(),
    ):
        helper.transcribe(net, {"filepath": str(path), "track_name": path.stem})
    return np.array(answer, dtype=float).reshape(-1, 4)


def run(device):
    helper, net = model_at(device)
    for path in sorted(Path("input").glob("*.wav")):
        key = path.stem
        if key != file_sha256(path):
            raise ValueError("Anonymous input changed")
        folder = Path("forecast") / key
        folder.mkdir(parents=True)
        try:
            values = read(helper, net, path)
            if not np.isfinite(values).all() or np.any(values[:, 1] < values[:, 0]):
                raise ValueError("Invalid output intervals")
            with _atomic_file(folder / "yourmt3.npy") as f:
                np.save(f, values, allow_pickle=False)
            write_pitch_midi(values, folder / "yourmt3.mid")
            result = {"notes": len(values)}
        except Exception as exc:  # noqa: BLE001 - never silently exclude an input
            traceback.print_exc()
            result = {"failed": type(exc).__name__}
        _write_record(folder / "attempt.json", {"yourmt3": result})
        print(key[:9], result, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
