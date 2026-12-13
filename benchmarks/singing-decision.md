# Singing test decisions

Use every mixture in the [original protocol](singing.md), including exact silence. A resting singer can produce the same mixture at two levels and silent unaccompanied excerpts may be byte-identical. Keep all scheduled windows and their audio hashes, count them within their work or singer, and do not claim independent trials for each window.

The primary reading is the mean frame posterior of three 40,354-parameter models trained for 20 epochs. Seeds 158, 241 and 763 use the same train and development mixtures. Select the epoch maximizing development pitch F1 within each fit. On 134 development examples, the ensemble decision cut was 0.70. Estimate pitch within a half-step of the strongest local band using the adjacent two bins. A frame below the cut is silence.

Also compare the first training seed alone at 0.75, a three-frame median filter on ensemble pitch and presence at 0.70, and a fixed harmonic salience control at 1.15 in its own units. All cuts maximize the pooled development pitch F1 on a fixed grid. Use simultaneous, unsmoothed ensemble decisions as primary even when another version grades better. Count frames in each work before averaging over the four withheld alto songs. For Vocadito, aggregate frame counts by singer before averaging over singers. Pure instrumental false alarm rates use the pooled duration. Report all supports and an explicit score for zero reference frames.

Do not release the reserved F0 contours before sealing all mixture forecasts. The test only measures dominant vocal pitch over unrelated instruments, with separate known sources. There is no guarantee that these sounds resemble a soloist in a naturally recorded orchestra. Measure any vocal decisions in the symphony separately.
