# Contributing to Inverse Orchestra

The [roadmap](ROADMAP.md) sets the milestones. The [research experiments](docs/roadmap.md) list open questions and how to measure progress. A small negative result with a sound control is useful.

## Make a change

1. Set up Python 3.12 using the [quick start](README.md#try-a-one-note-experiment).
2. Keep inference separate from grading. Use synthetic fixtures for tests. Keep local recordings, pretrained models and generated editions in the ignored directories.
3. Add a regression test for the behavior you change. Run `make check`. For notation changes, inspect a score and the associated player parts, including pickup and transposition.
4. Stage explicit paths, inspect `git diff --cached`, and run `make check-repo`. Commit coherent milestones and push them to your working branch. Describe the hypothesis, checks, limitations and any changes made after seeing grades.

The index check tests file inclusion and encoding. Human review still matters for secrets, ownership, permissions and external code. See [resources](docs/resources.md).

## Research contributions

Record the input manifest, revision, runtime environment and evaluation split. For an accuracy change, include before and after counts and state whether any work or performer appears in both sets. Preserve failed first attempts. Follow the [evaluation protocol](docs/evaluation.md).

When proposing a model or dataset, provide its source, integrity checks and terms. Discuss how to obtain it locally. Avoid attaching model files, private recordings or unreviewed output archives to an issue or pull request.

By contributing original code you agree to license it under the project's [AGPL-3.0-only terms](LICENSE). Keep attribution and notices for any approved third-party material.
