# A chamber transfer test with incidental doublings

Can measurements of a fitted instrument help assign the right pitches to string, woodwind and brass players? The primary comparison holds the supplied roster and the note observations fixed. Test a new collection and full performances. Score the actual output, with acoustic and written tasks separate.

## Data

Use the [University of Rochester Multi-Modal Music Performance dataset](https://labsites.rochester.edu/air/projects/URMP.html) of Bochen Li, Xinzhao Liu, Karthik Dinesh, Zhiyao Duan and Gaurav Sharma. See the [dataset documentation](https://labsites.rochester.edu/air/projects/URMP/URMP_doc.pdf) and [pinned mirror](https://huggingface.co/datasets/Eredis02/URMP/tree/58177a0f0f816e621b3d5d304c5fd1a03c035a86). The mixtures combine separately recorded, coordinated performances. They do not model a naturally recorded room. The pretrained detectors' exposure is unknown. Use these resources for local research only. Do not redistribute recordings, performances of the supplied arrangements, score data, models or labels in the repository.

- Include every complete ensemble whose players belong to the [twelve-family library](../docs/research/library.md). Ten of the 44 mixes include saxophone and fall outside this test. Use all remaining 34 mixes spanning 26 work abbreviations.
- Develop on 01, 03, 05, 13, 17, 18, 26, 31, 38 and 42. Hold out the other 24 mixes and their 17 work abbreviations for transfer. Separate re-orchestrations of the same piece stay together. The split uses catalogue names and roster alone.
- Give the reader an anonymous mono mixture and an **unordered** list of instruments, including the number of identical instruments. Do not expose track order, filename, repertoire, score, duration metadata, clean stems or timings. No grouping of test performances at inference.
- Verify every audio digest. Never fetch test MIDI or note annotations before a freeze of code, settings, models and all predictions, including failure records. Predeclare variants and decisions after development and before test inference. Keep local evidence versioned, retain a first-run seal independently, report any repairs to grading and use unchanged predictions.

## Targets

The primary result is section-aware attack F1 at 100 ms against the performed note annotations. Match MIDI pitch and instrument exactly, preserving multiplicity. Also report 50 ms tolerance, pitch alone and agreement with assigned desk order among instruments of the same type. Include errors from every work, assigning zero to failed predictions. No alignment, score-based tempo correction, octave or part swaps.

For notation, read the supplied MIDI score independently of the played note timings. Audit its meter, repeat and transposition conventions on development material. Report MIDI-exact rational position and duration, absolute bars where available, and separately count material whose written position is unverified. Grace notes, spelling and print quality require their own checks. Never infer missing answer data from any prediction.

Average takes or arrangements within each work, then works equally. Report pooled counts, per-work results, 95% work bootstrap intervals with 20,000 draws and seed 6251. A calibration gain must survive the comparison with the same model using a shared profile. Direct performance comparisons and ability to reconstruct a reference score are different claims.
