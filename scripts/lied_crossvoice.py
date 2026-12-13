"""Cross-rendition forecasts from existing fits and a separate fixed-epoch control."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.lied.audio import prepare
from experiments.lied.decode import Settings
from experiments.lied.infer import DEFAULT, DIGEST, performance
from experiments.lied.network import load
from experiments.lied.read import posterior
from experiments.provenance import begin_run, file_sha256, verify_run

from .lied_data import DEV, HOME, LEARN, TEST, TRAIN
from .lied_fit import LEARNING_SEAL, ROOT, learning_rows
from .lied_grade import AUDIO

RUN = Path("runs/lied-sensitivity/crossvoice-replay")
REPORT = Path("outputs/lied-sensitivity/crossvoice-replay.json")
FIXED_FITS = Path("runs/lied-sensitivity/fixed26-fit")
FIXED_EPOCHS = 26
GPU_FRACTION = 0.15
GPU_LIMIT_BYTES = 3_600_000_000
AUDIO_SEAL = "ae7f49c68735ae3b2e2b7fee302ae957aa192f8759943d821e01f751277b0c11"
DEV_SEAL = "b6d9daabb8552429ca4dd1620edcda089556828280c166814822425af6cb15b9"
SINGERS = ("hu33", "sc06")
GATES = ("published", "fit_default")


def fit_plan():
    """Use the retained development seal to authenticate the selected weights."""
    verify_run(Path.cwd(), HOME / "dev", DEV_SEAL)
    dev = json.loads((HOME / "dev" / "scores.json").read_text())
    rows = learning_rows()
    if {r["song"] for r in rows} != set(TRAIN) | set(DEV) or len(rows) != 34:
        raise ValueError("Learning panel no longer agrees with the published split")
    expected_dev = {(s, p.upper()) for s in DEV for p in SINGERS}
    selected_on = {(r["song"], r["performance"]) for r in rows if r["song"] in DEV}
    if selected_on != expected_dev or set(TEST) & {r["song"] for r in rows}:
        raise ValueError("Invalid separation of training, development and test songs")
    files = [LEARN / "seal.json", HOME / "dev" / "seal.json", HOME / "dev" / "scores.json"]
    plan, evidence = {}, {}
    for tag in SINGERS:
        fit = ROOT / tag
        seal = dev["development_fits"][tag]
        outputs = verify_run(Path.cwd(), fit, seal)
        spec = json.loads((fit / "freeze.json").read_text())
        settings = spec["settings"]
        history = json.loads((fit / "history.json").read_text())
        if settings["variant"] != tag or settings["learning_seal"] != LEARNING_SEAL:
            raise ValueError("One-performer fit provenance changed")
        if history["mode"] != tag or history["best"] != max(
            history["records"], key=lambda r: r["objective"]
        ):
            raise ValueError("History does not support the recorded checkpoint choice")
        trained = [r for r in rows if r["song"] in TRAIN and r["performance"].lower() == tag]
        if len(trained) != 13 or {r["song"] for r in trained} != set(TRAIN):
            raise ValueError("Unexpected parameter-training exposure for singer fit")
        path = fit / "singer.npz"
        digest = outputs[str(path)]
        if digest != history["sha256"]:
            raise ValueError("History has a different selected model")
        files.extend([fit / "freeze.json", fit / "seal.json", fit / "history.json", path])
        plan[tag] = path, digest
        evidence[tag] = {
            "seal": seal,
            "model": digest,
            "epoch_selected": history["best"]["epoch"],
            "epoch_budget": settings["epochs"],
            "seed": settings["seed"],
            "parameter_training": {
                "performance": tag.upper(),
                "songs": sorted(TRAIN),
                "recordings": len(trained),
            },
            "epoch_selection": {
                "performances": sorted(p.upper() for p in SINGERS),
                "songs": sorted(DEV),
                "recordings": len(selected_on),
            },
        }
    return plan, evidence, files


def donor_rows(rows, tag):
    """The one-performer optimizer may read only the thirteen fitting songs."""
    if tag not in SINGERS:
        raise ValueError("Unknown donor performance")
    selected = [r for r in rows if r["song"] in TRAIN and r["performance"].lower() == tag]
    if len(selected) != len(TRAIN) or {r["song"] for r in selected} != set(TRAIN):
        raise ValueError("Training rows do not contain exactly the thirteen donor songs")
    return selected


def _fixed_material():
    """Authenticate the metadata and only the selected labeled training bytes."""
    seal = LEARN / "seal.json"
    pairs = LEARN / "pairs.json"
    if file_sha256(seal) != LEARNING_SEAL:
        raise ValueError("Unexpected learning seal")
    files = json.loads(seal.read_text())["outputs"]
    if file_sha256(pairs) != files[str(pairs)]:
        raise ValueError("Learning catalogue changed")
    rows = json.loads(pairs.read_text())
    groups = {tag: donor_rows(rows, tag) for tag in SINGERS}
    media = [
        LEARN / folder / (r[field] + suffix)
        for group in groups.values()
        for r in group
        for folder, field, suffix in (("wav", "wave", ".wav"), ("csv", "notes", ".csv"))
    ]
    if any(file_sha256(p) != files[str(p)] for p in media):
        raise ValueError("An original fitting signal or label has changed")
    return groups, [seal, pairs, *media]


def _fit_final(rows, destination, initial, device):
    from experiments.lied.network import Reader, save
    from experiments.lied.train import Passages, loss
    from experiments.singing.network import load as original

    seed, batch = 743, 16
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    passages = Passages(LEARN, rows, device)
    base = original(*initial, "cpu")[0]
    net = Reader(base).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FIXED_EPOCHS, eta_min=0.00015
    )
    records = []
    for epoch in range(FIXED_EPOCHS):
        losses = []
        for _ in range((passages.steps + batch - 1) // batch):
            x, *labels = passages.batch(batch, rng, True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                result = net(x)
            objective = loss(result, labels, keyboard_weight=0.5, ctc=0.06)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
            losses.append(float(objective.detach()))
        schedule.step()
        records.append({"epoch": epoch + 1, "mean_training_loss": float(np.mean(losses))})
        print(destination.stem, epoch + 1, round(records[-1]["mean_training_loss"], 4), flush=True)
    save(net, destination)
    digest = file_sha256(destination)
    loaded = load(destination, digest, "cpu")
    if any(
        not torch.equal(p.detach().cpu(), loaded.state_dict()[k])
        for k, p in net.state_dict().items()
    ):
        raise ValueError("The final-epoch weight file did not reproduce its parameters")
    return {
        "model": digest,
        "epoch_selected": FIXED_EPOCHS,
        "epoch_budget": FIXED_EPOCHS,
        "seed": seed,
        "training_updates_per_epoch": (passages.steps + batch - 1) // batch,
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else 0,
        "training_history": records,
    }


def fit_fixed(dest=FIXED_FITS, device="cpu"):
    """Fit twice, writing only final checkpoints and no development predictions."""
    from experiments.lied.control import CALIBRATION
    from experiments.lied.control import sources as originals

    torch.set_num_threads(3)
    fraction = 0.0
    if device == "cuda":
        capacity = torch.cuda.get_device_properties(0).total_memory
        fraction = min(GPU_FRACTION, GPU_LIMIT_BYTES / capacity)
        torch.cuda.set_per_process_memory_fraction(fraction)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    groups, initial_inputs = _fixed_material()
    initial = originals()[0]
    if file_sha256(initial[0]) != initial[1]:
        raise ValueError("Underlying singing weights changed")
    target = {tag: dest / f"{tag}.npz" for tag in SINGERS}
    receipt = dest / "exposure.json"
    run = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            Path(__file__),
            CALIBRATION,
            initial[0],
            "scripts/lied_data.py",
            "benchmarks/lied.md",
            *initial_inputs,
            *sorted(Path("experiments/lied").glob("*.py")),
            *sorted(Path("experiments/singing").glob("*.py")),
        ],
        outputs=[*target.values(), receipt],
        settings={
            "device": device,
            "gpu_fraction": fraction,
            "gpu_limit_bytes": int(fraction * capacity) if device == "cuda" else 0,
            "epochs": FIXED_EPOCHS,
            "selection": "last epoch only",
            "validation": False,
        },
    )
    exposure = {}
    for tag in SINGERS:
        echo = _fit_final(groups[tag], target[tag], initial, device)
        exposure[tag] = echo | {
            "parameter_training": {
                "performance": tag.upper(),
                "songs": sorted(TRAIN),
                "recordings": len(groups[tag]),
            },
            "epoch_selection": {"performances": [], "songs": [], "recordings": 0},
        }
        if device == "cuda":
            torch.cuda.empty_cache()
    with receipt.open("x") as out:
        json.dump(exposure, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    seal = run.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Fixed 26 fit seal", seal)
    return seal


def fixed_plan(folder, digest):
    products = verify_run(Path.cwd(), folder, digest)
    manifest = json.loads((folder / "freeze.json").read_text())["settings"]
    if manifest.get("validation") is not False or manifest.get("epochs") != FIXED_EPOCHS:
        raise ValueError("Expected the fixed-epoch, no-validation control")
    exposure = json.loads((folder / "exposure.json").read_text())
    plan = {}
    for tag, report in exposure.items():
        path = folder / f"{tag}.npz"
        if (
            tag not in SINGERS
            or report["model"] != products[str(path)]
            or report["epoch_selected"] != FIXED_EPOCHS
            or report["epoch_selection"]["recordings"]
        ):
            raise ValueError("Unexpected selected training state")
        plan[tag] = path, report["model"]
    if set(plan) != set(SINGERS):
        raise ValueError("Expected both donor fits")
    files = [folder / "seal.json", folder / "freeze.json", *map(Path, products)]
    return plan, exposure, files


def predict(dest=RUN, threads=5, *, fixed_fit=None, fixed_digest=None):
    """The estimator receives held audio only. Grade in a separate invocation."""
    if not 1 <= threads <= 6:
        raise ValueError("Use one to six CPU threads")
    torch.set_num_threads(threads)
    if fixed_fit is not None:
        sources, exposure, inputs = fixed_plan(fixed_fit, fixed_digest)
        gates = {"fit_default": Settings()}
    else:
        sources, exposure, inputs = fit_plan()
        bank = DEFAULT / "model.json"
        if file_sha256(bank) != DIGEST:
            raise ValueError("Published operating point changed")
        config = Settings(**json.loads(bank.read_text())["decoder"])
        if config.off != 0.75 or Settings().off != 0.45:
            raise ValueError("Unexpected decoder silence biases")
        gates = {"published": config, "fit_default": replace(config, off=Settings().off)}
        inputs.append(bank)
    assets = verify_run(Path.cwd(), AUDIO, AUDIO_SEAL)
    audio = {Path(p).stem: Path(p) for p in assets}
    if len(audio) != 14:
        raise ValueError("Expected every complete held waveform")
    paths = {h: dest / "estimates" / (h + ".npz") for h in audio}
    run = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            Path(__file__),
            AUDIO / "seal.json",
            *audio.values(),
            *inputs,
            *sorted(Path("experiments/lied").glob("*.py")),
        ],
        outputs=[*paths.values(), dest / "exposure.json"],
        settings={
            "device": "cpu",
            "threads": threads,
            "gates": {k: asdict(s) for k, s in gates.items()},
            "fixed_fit": str(fixed_fit) if fixed_fit is not None else None,
            "fixed_digest": fixed_digest,
        },
    )
    models = {k: load(p, d, "cpu") for k, (p, d) in sources.items()}
    for key, path in audio.items():
        wave, sr = sf.read(path, dtype="float32", always_2d=True)
        x, n = prepare(wave, sr)
        result = {"samples": len(wave), "sample_rate": sr}
        for name, state in models.items():
            data = posterior([state], x, n, "cpu")
            for k, settings in gates.items():
                reading = performance(data, settings, len(wave) / sr)
                result[f"{name}_{k}_pitch"] = reading.pitch
                result[f"{name}_{k}_notes"] = reading.notes
        paths[key].parent.mkdir(exist_ok=True, parents=True)
        with paths[key].open("xb") as f:
            np.savez_compressed(f, **result)
        print("Completed", key[:10], flush=True)
    with (dest / "exposure.json").open("x") as f:
        json.dump(exposure, f, indent=2, sort_keys=True)
        f.write("\n")
    seal = run.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Cross-rendition forecast seal", seal)
    return seal


def grade(run, seal, output=REPORT):
    """Use sealed first detector controls and grade both fits in both renditions."""
    from .lied_grade import ANSWERS
    from .lied_sensitivity import (
        BOOTSTRAP,
        FORECAST_SEAL,
        LABEL_SEAL,
        SEED,
        Reference,
        event_counts,
        frame_counts,
        frame_truth,
        paired,
        panel_summary,
        verified_panel,
        write_report,
    )

    signed = verify_run(Path.cwd(), run, seal)
    original, pairs, _ = verified_panel()
    expected = {str(run / "estimates" / f"{key}.npz") for key in original}
    if set(signed) != expected | {str(run / "exposure.json")}:
        raise ValueError("Cross-rendition forecast is incomplete")
    specs = json.loads((run / "freeze.json").read_text())["settings"]
    exposure = json.loads((run / "exposure.json").read_text())
    fixed = specs["fixed_fit"] is not None
    if fixed:
        _, checked, _ = fixed_plan(Path(specs["fixed_fit"]), specs["fixed_digest"])
        gates = ("fit_default",)
        if specs["gates"] != {"fit_default": asdict(Settings())}:
            raise ValueError("Fixed-epoch comparison requires the historical untuned gate")
    else:
        _, checked, _ = fit_plan()
        gates = GATES
    if exposure != checked or specs["device"] != "cpu":
        raise ValueError("Cross-rendition exposure evidence changed")
    controls = ("original", "smooth", "single", "adapted")
    trials = {key: [] for key in (*controls, *(f"{t}_{g}" for g in gates for t in SINGERS))}
    for row in pairs:
        wave = row["wave"]
        reference = Reference.load(ANSWERS / "csv" / (row["notes"] + ".csv"))
        with (
            np.load(original[wave], allow_pickle=False) as first,
            np.load(
                run / "estimates" / (wave + ".npz"),
                allow_pickle=False,
            ) as next_run,
        ):
            if any(int(first[k]) != int(next_run[k]) for k in ("samples", "sample_rate")):
                raise ValueError("Old and new prediction support differs")
            truth = frame_truth(reference, len(first["adapted_pitch"]))
            for name, trial in trials.items():
                data = first if name in controls else next_run
                count = frame_counts(truth, data[f"{name}_pitch"]) | event_counts(
                    reference.voice,
                    data[f"{name}_notes"],
                )
                trial.append({**row, "counts": count})

    def fitted_rows(gate, opposite):
        return [
            r
            for tag in SINGERS
            for r in trials[f"{tag}_{gate}"]
            if (r["performance"].lower() != tag) == opposite
        ]

    summaries = {}
    for gate in gates:
        by_evaluation = {}
        for tag in SINGERS:
            opposite = next(k for k in SINGERS if k != tag)

            def condition(name, performance):
                return panel_summary(
                    [r for r in trials[name] if r["performance"].lower() == performance]
                )

            one = {
                "same": condition(f"{tag}_{gate}", tag),
                "opposite": condition(f"{opposite}_{gate}", tag),
            }
            one.update({k: condition(k, tag) for k in controls})
            by_evaluation[tag.upper()] = {
                "scores": one,
                "same_fit": tag,
                "opposite_fit": opposite,
                "opposite_minus": {k: paired(one["opposite"], one[k]) for k in ("same", *controls)},
            }
        total = {
            "same": panel_summary(fitted_rows(gate, False)),
            "opposite": panel_summary(fitted_rows(gate, True)),
        }
        total.update({k: panel_summary(trials[k]) for k in controls})
        summaries[gate] = {
            "by_evaluation": by_evaluation,
            "pooled_renditions": total,
            "opposite_minus": {k: paired(total["opposite"], total[k]) for k in ("same", *controls)},
        }
    data = {
        "status": (
            "post hoc fixed-epoch donor fits without validation"
            if fixed
            else "post hoc with opposite singers used for original epoch selection"
        ),
        "sources": {
            "cross_forecast_seal": seal,
            "first_forecast_seal": FORECAST_SEAL,
            "label_seal": LABEL_SEAL,
            "grader": file_sha256(Path(__file__)),
            "shared_counts": file_sha256(Path("scripts/lied_sensitivity.py")),
        },
        "bootstrap": {"draws": BOOTSTRAP, "seed": SEED},
        "decoder": specs["gates"],
        "fit_exposure": exposure,
        "results": summaries,
        "recordings": trials,
    }
    write_report(output, data)
    print("Cross-rendition report", output, file_sha256(output))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="step", required=True)
    p = cmd.add_parser("predict")
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--fixed-fit", type=Path)
    p.add_argument("--fixed-digest")
    f = cmd.add_parser("fit-fixed")
    f.add_argument("--run", type=Path, default=FIXED_FITS)
    f.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    g = cmd.add_parser("grade")
    g.add_argument("--run", type=Path, default=RUN)
    g.add_argument("--report", type=Path, default=REPORT)
    g.add_argument("--digest", required=True)
    p = parser.parse_args()
    if p.step == "predict":
        if bool(p.fixed_fit) != bool(p.fixed_digest):
            parser.error(
                "Supply the fixed fit folder and its independently retained digest together"
            )
        predict(p.run, p.threads, fixed_fit=p.fixed_fit, fixed_digest=p.fixed_digest)
    elif p.step == "fit-fixed":
        fit_fixed(p.run, p.device)
    else:
        grade(p.run, p.digest, p.report)


if __name__ == "__main__":
    main()
