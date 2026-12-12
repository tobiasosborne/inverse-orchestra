"""Infer, audit, publish, and perturb score-only orchestral expression."""

import argparse
import json
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median

from symphony.engraving import audit_publication, publish
from symphony.expression import (
    ExpressionConfig,
    ExpressionPlan,
    infer_expression,
    validate_expression,
)
from symphony.score import PPQ, Score


def _estimate(score, config):
    plan = infer_expression(score, config)
    validate_expression(score, plan)
    return plan


def _frames(score):
    grouped = defaultdict(list)
    for _, attack in score.rows():
        grouped[round(attack.start * 25)].append(attack.velocity)
    return {tick: round(median(values)) for tick, values in sorted(grouped.items())}


def _perturb(score, frames, rng, method):
    values = list(frames.values())
    if method == "shuffle":
        rng.shuffle(values)
    elif method == "jitter":
        values = [max(1, min(127, v + rng.randint(-3, 3))) for v in values]
    else:
        values = [round(median(values))] * len(values) if values else []
    altered = dict(zip(frames, values, strict=True))
    attacks = tuple(
        replace(attack, velocity=altered.get(round(attack.start * 25), attack.velocity))
        for attack in score.attacks
    )
    return replace(score, attacks=attacks)


def _summary(plan):
    marked = {m.chair for m in plan.dynamics} | {h.chair for h in plan.hairpins}
    return {
        "score_sha256": plan.score_sha256,
        "plateaus": sum(e.kind == "level" for e in plan.supports),
        "wedge_contours": sum(e.kind != "level" for e in plan.supports),
        "part_dynamics": len(plan.dynamics),
        "part_wedges": len(plan.hairpins),
        "marked_chairs": len(marked),
        "abstention": dict(plan.diagnostics),
    }


def _footprint(plan):
    return {
        (wedge.chair, beat, wedge.direction)
        for wedge in plan.hairpins
        for beat in range(wedge.start // PPQ, (wedge.stop - 1) // PPQ + 1)
    }


def _overlap(a, b):
    return len(a & b) / len(a | b) if a or b else None


def controls(score, config, *, replicates=8, seed=312):
    """Keep attack relationships and score structure while perturbing group velocities."""
    plan = _estimate(score, config)
    original = _footprint(plan)
    rng = random.Random(seed)
    frames = _frames(score)
    conditions = {"constant": 1, "shuffle": replicates, "jitter": replicates}
    summaries = {}
    for method, repeats in conditions.items():
        reports = []
        for _ in range(repeats):
            trial = _estimate(_perturb(score, frames, rng, method), config)
            output = _summary(trial)
            output.pop("abstention")
            output["directional_quarter_overlap"] = _overlap(original, _footprint(trial))
            reports.append(output)
        summaries[method] = reports
    return {"original": _summary(plan), "controls": summaries}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    infer = commands.add_parser("infer")
    infer.add_argument("score", type=Path)
    infer.add_argument("plan", type=Path)
    infer.add_argument("--minimum-change", type=float, default=13)
    verify = commands.add_parser("verify")
    verify.add_argument("score", type=Path)
    verify.add_argument("plan", type=Path)
    compare = commands.add_parser("controls")
    compare.add_argument("report", type=Path)
    compare.add_argument("scores", type=Path, nargs="+")
    compare.add_argument("--replicates", type=int, default=8, choices=range(1, 21))
    build = commands.add_parser("publish")
    build.add_argument("score", type=Path)
    build.add_argument("plan", type=Path)
    build.add_argument("directory", type=Path)
    build.add_argument("--title", default="Untitled")
    build.add_argument("--subtitle", default="")
    build.add_argument("--composer", default="")
    build.add_argument("--workers", type=int, default=2, choices=range(1, 7))
    build.add_argument("--no-pdf", action="store_true")
    audit = commands.add_parser("audit")
    audit.add_argument("score", type=Path)
    audit.add_argument("directory", type=Path)
    audit.add_argument("--audit-sha256")
    args = parser.parse_args(argv)
    if args.action == "controls":
        report = {
            str(path): controls(Score.load(path), ExpressionConfig(), replicates=args.replicates)
            for path in args.scores
        }
        with args.report.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"Compared {len(report)} score ledgers. Saved {args.report}")
        return
    score = Score.load(args.score)
    if args.action == "infer":
        plan = _estimate(score, ExpressionConfig(minimum_change=args.minimum_change))
        plan.save(args.plan)
        result = _summary(plan)
    elif args.action == "verify":
        plan = ExpressionPlan.load(args.plan)
        validate_expression(score, plan, replay=True)
        result = _summary(plan)
    elif args.action == "audit":
        manifest = audit_publication(score, args.directory, expected_audit_sha256=args.audit_sha256)
        result = manifest.get("expression", {})
    else:
        plan = ExpressionPlan.load(args.plan)
        validate_expression(score, plan, replay=True)
        manifest = publish(
            score,
            args.directory,
            title=args.title,
            subtitle=args.subtitle,
            composer=args.composer,
            workers=args.workers,
            part_musicxml=True,
            pdf=not args.no_pdf,
            expression=plan,
        )
        result = manifest["expression"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
