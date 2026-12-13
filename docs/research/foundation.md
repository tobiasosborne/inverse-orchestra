# Recovering the orchestral bass line

## Decision before historical grading

This is development on the exposed Beethoven Symphony Excerpts Dataset. Fit on passages 01–10, choose settings on 11–12 and compare frozen alternatives on all 32 historical takes of 13–20. No labels, work identity, catalogue-specific ranges or clock enter the [reader](../../experiments/foundation/).

The primary comparison is **full versus joint** on pooled section-aware cello and double-bass attack F1 within 100 ms. Keep correct one-to-one counts, precision and recall, symphony-balanced scores, the 50 ms and release tests and the cost to the entire ensemble, with and without section identity. Count changes to other sections as failures.

Recompute [joint](../../experiments/orchestral_evidence/listen.py) from all five acoustic views and check every event against the [first sealed BSED ledger](../../benchmarks/symphony-first-seals.json) before revision. Desk assignment within each section occurred after detection. Check against the same desk-neutral identity. All 80 comparisons passed. Save ten readings for every take, including an octave-copy control, a refit excluding octave proposals and explicit partner evidence, a refit without new waveform features, shuffled waveform rows, a WAV-and-attacks-only fit, an unprotected path, additions alone and removals alone.

All predictions and edit records were preserved **before** grading the historical split. The base checkout was `f40e3aab708c74a966ea10a8c1aa5af8906c022d` plus the study sources recorded by hash.

| Record | SHA-256 |
| --- | --- |
| Passage-withheld training inputs | `d0b17002270b40bb0e47a2fc0c30dad240e9a2bfdec59780cb67ccaa882643ce` |
| Fitted model arrays | `2ae14f77f2ba804db315317a61e27f26e9222e9619d4edca83ba4d2f509ef04b` |
| Training seal | `945c24ef73b3e3b4d6bd557a2ff8abdb0bb978e785de53341bda3edcb628a48b` |
| Prediction input freeze | `3bd6bde8573d3e8c3811e677551a81f1c29bf94d7fa19e69793decba7f65d77c` |
| First prediction seal | `77b14a3fcbf3b6df4aa3abbf02cc016d354b1498a8f386a9c97b357bfcf51ce7` |
