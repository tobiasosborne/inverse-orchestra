# Project handoff · 13 December 2026

**Paused.** No experiment, training run or publication job is pending.
The last verified implementation is `ac2889ffdbc0538ece3eb7502d77bce6a9b6d984`
on `main`. Its CPU suite passed 983 tests, the waveform demo selected A4
and GitHub Actions passed. This handoff changes documentation only.

## This branch: trainable instruments · 15 December 2026

**Paused with the foundation finished and the model training not started.**
[chain/README.md](chain/README.md) is the place to begin. It has the design,
the baselines, the data and a brief for each approach.

**Done.** A differentiable chain from notes to microphone with exchangeable
parts, a 6.3-hour corpus, one benchmark for unseen players and one for
mixtures, contract tests, and baselines. The [numbers](benchmarks/chain-baselines.json)
come from one run of each. The full test suite passes (995 passed, 8 skipped).

**Heard on 15 December.** The maintainer found our fitted quartet worse than
a real one disturbed to the same loudness-weighted harmonic error, because
it sounds computer generated.
Copying in the independent movement of the real harmonics made it much
better. Removing that movement, or the breath and attacks, from the real
recording did not make it as bad as ours. [Listening test](docs/research/quartet-by-ear.md).

**Next, in order:**

1. Add scores for movement, attacks and breath, and a blind listening page,
   to the benchmark. Average harmonic error does not capture what was heard.
2. Launch four Opus agents in parallel, one for each approach A to D in the
   guide: pulse shapes, shared network with player codes, neural renderer,
   timbre from a prompt. Each owns its own new files and leaves the core alone.
3. Fetch URMP and the TU Berlin Beethoven, and write their readers in
   `chain/corpus.py`. Finish the Medley-solos download.
4. Compare the four on the same tables, listen side by side, and write down
   strengths and weaknesses.
5. Try new models built from what that shows, starting with approach E,
   generated movement on editable harmonics. The maintainer expects the
   best instrument model to come from this step.

**On the research workstation:**

| What | Where |
| --- | --- |
| Corpus, ready to use | `data/chain/corpus` |
| Downloaded archives | `/mnt/inverse-orchestra/source`, a folder on the Windows F: drive |
| Baseline audio beside the true recordings | `outputs/chain/bench`, `outputs/chain/mix` |

The F: folder needs mounting again after WSL restarts:

```bash
sudo mount -t drvfs 'F:\inverse-orchestra' /mnt/inverse-orchestra -o metadata,uid=1000,gid=1000,umask=022
```

## The transcription project

The goal remains a playable orchestral edition from **one recording**.
Both five-movement Mahler II drafts require substantial musical correction.
The [roadmap](ROADMAP.md) defines success. The [experiment plan](docs/roadmap.md)
records which approaches remain experimental.

## What to open

The [field guide](docs/field-guide.html) works offline from a source checkout.
The paths below are relative to the project root on the research workstation.
Audio, fitted models, references and generated editions stay out of Git.

| Purpose | Local path |
| --- | --- |
| Single-file guide with 21 audio excerpts and three score pages | `outputs/guide/Inverse-Orchestra.html` |
| Listening library | `outputs/library-desk/index.html` |
| Revised Amsterdam Andante, 30-page conductor score | `outputs/andante-ink/proofs/amsterdam/both/edition/conductor.pdf` |
| Follow the revised bass figure on pages 4–5 | `outputs/andante-desk/index.html#movement=amsterdam-both&bar=54` |
| Compare the concert and the two rhythms | `outputs/andante-example/index.html` |
| Amsterdam and DuPage books, both with earlier Andante readings | `outputs/festival/edition/mahler-ii.pdf` and `outputs/symphony/review/mahler-ii.pdf` |
| Compare bar counts across all five movements | `outputs/count-disputes/index.html` |
| New music from fitted settings and two recovered scores | `outputs/visiting/lantern/listen.html` and `outputs/tern/study/desk/index.html` |

## Decisions that should survive a restart

- **Keep the default listener.** The [60-recording comparison](docs/research/frontier.md)
  found an orchestral section-assignment advantage over Dettato and YourMT3+.
  The published PHENICX pitch test favored Dettato. The chamber comparison
  has training overlap. The [aggregate data](benchmarks/frontier-results.json)
  support a narrow result on these recordings. General leadership in
  transcription and a first-of-its-kind claim remain unestablished.
- **Keep the original books separate from the revision.** Amsterdam V used a
  recovery after interruption. DuPage IV used a bounded retry. Preserve
  the original failures and the [Amsterdam](docs/research/festival.md)
  and [DuPage](docs/research/symphony.md) receipts.
- **The Andante is development material.** The two-recording timing repair
  and grade-informed 3/8 choice contributed to 191 exact matches out of
  341 predictions and 342 reference attacks in 36 examined measures.
  All 67 extra spelling matches came from one bass figure. The
  [55.93% F1](docs/research/andante-reading.md) does not describe the
  complete movement. The [Scherzo sample](docs/research/scherzo-print.md)
  recovered only 14 exact events after revision, all strings.
- **Keep synthesis and scoring distinct.** [The Tern](docs/research/tern.md)
  exposed a tradeoff between recovering harp and losing cello and horn.
  [Searching by resynthesis](docs/research/joint.md) reduced audio loss
  much more reliably than it improved written notes. The public baseline
  comparison did not test that search. See the [prior work](docs/research/frontier.md#what-synthesis-contributes).

## When work resumes

1. Start with cumulative beat count, pickup and written unit on new works.
   Include real tempo changes, cuts and repeats. Use the paired clock
   comparison to flag uncertain passages. A disagreement alone cannot
   tell us which score to edit.
2. Test whether a specialist can add a missing line without overwriting
   stronger sections. Include pieces without the target instrument.
   Compare the same pitches and times with and without the specialist.
3. For synthesis-driven edits, keep the same candidates and edit budget
   across the detector, spectrum and waveform controls. Fit timbre on
   separate audio and measure both held-out sound and exact written change.
   Check for extra notes that merely compensate for a poor instrument fit.

Use the [evaluation protocol](docs/evaluation.md) and [benchmark index](benchmarks/README.md).
Record the split, inputs, software and success criterion before inference.
Keep the first prediction and its digest, including failures. Use fresh run
directories. The [workbench manual](docs/workbench.md) covers publication,
readback and separate revisions. No retained study needs to be rerun to
inspect the current results.
