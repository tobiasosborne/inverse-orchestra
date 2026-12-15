# Working in Inverse Orchestra

- Read the [project overview](README.md), [roadmap](ROADMAP.md) and [research experiments](docs/roadmap.md). Run commands from the repository root.
- The [project handoff](HANDOFF.md) records the latest verified state, local artifact locations and open research questions.
- Trainable, differentiable instrument models live on the branch `explore/differentiable-chain`. Switch to it and start with `chain/README.md`.
- Keep the transcriber independent of the reference score and test metadata. Record any reference-informed work as development. Preserve the first prediction and its hash. See [evaluation](docs/evaluation.md).
- Use `make check` for the CPU suite. Use `make demo` to exercise native waveform scoring without external assets. Validate exports after changes to musical timing, pitch spelling or part identity.
- This is a public repository. Keep recordings, fonts, sound banks, weights, caches, generated scores and secrets local. Review staged paths and run `make check-repo` before publishing.
- Commit and push regularly at tested milestones on the current working branch when the task authorizes publication. Respect any narrower instructions in the current request. Never force-push shared history.
