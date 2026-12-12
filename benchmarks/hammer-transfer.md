# Does synthetic pretraining transfer to unfamiliar recorded pianos?

The KRAISLER solo-detector follow-up suggested a gain from synthesized exercises when real data were scarce. Those recordings have already been graded. Test on a separate, previously unused MusicNet panel. Use saved networks and thresholds without adapting to this collection. This is a new transfer test for this project. The upstream models' exposure to recordings in MusicNet is unknown.

## Panel

Use the first 40 seconds from sample zero of 24 [MusicNet v1](https://zenodo.org/records/5120004) recordings in the [same pinned mirror](external-duet.md). Filter the official catalogue to Solo Piano, at least 40 seconds. Sort by SHA-256 of the UTF-8 string `hammer-1/<id>`. For each composer take the first eight distinct catalogue numbers, one recording per work, in this order.

- Bach, 2212 2210 2224 2229 2231 2307 2310 2237
- Beethoven, 2538 2593 2477 2512 2371 2590 2424 2567
- Schubert, 1773 1777 1764 1751 1734 1768 1755 1757

Retain every excerpt. Preserve anonymous audio hashes and all note predictions before releasing the CSV files. No identity, composer, tempo, timing shifts or score data enter inference. Report failed arms and treat them as empty predictions. This study uses public excerpts with score-aligned labels. Record any annotation or tuning issues separately without adjusting a grade.

## Comparison

Predict the pitches and onsets of piano keys. Compare the small phase-aware detector initialized on 1,800 updates of generated duets with a matched control initialized on 1,800 updates of real performances. Both then get the same 900 real updates. Real data for the primary comparison are the three mixes of KRAISLER training performance 01. The threshold is each model's previously selected standalone threshold on the original four development performances. Use one-to-one exact pitch matching within 100 ms. Average the three seed scores within a work, then the 24 works equally. Report the paired change and a 95% work bootstrap interval using 20,000 draws (seed 6251). Retain a positive transfer claim only if the interval is above zero.

Secondary comparisons use all eight real training performances, a 900-update scratch network, the original synthetic-only networks, 50 ms tolerance and the unmodified native grouping detector with a supplied solo piano roster. Check the effect of adding missing keys with the stricter development-selected thresholds. These follow-ups are descriptive. No ensemble or threshold selection using the external scores.
