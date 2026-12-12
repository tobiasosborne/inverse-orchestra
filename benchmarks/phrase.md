# Expressive variation beyond the median · external rendering study

The [transition study](transitions.md) reduced mean level error while making joins surprisingly uniform. Here we test whether a **distribution** of plausible movements can predict the variation between notes, and whether the variation across a phrase is better modeled jointly.

## Evidence boundary

Fit the extra gesture model only to the same eight KRAISLER violin training tracks. Use the existing frozen neural player and contextual estimator. The 12 other KRAISLER excerpts are now development material. Do not select any seed from the sound of the new evaluation recordings.

Use the first 90 seconds of all nine solo violin tracks in the [MusicNet catalogue](https://zenodo.org/records/5120004) by John Thickstun, Zaid Harchaoui and Sham M. Kakade. Retrieve CSV controls from the [pinned mirror](https://huggingface.co/datasets/DreamyWanderer/MusicNet/tree/15078b3037afe83bdcacb9cea14232e4debffd2b). Use BWV 1006 (2186, 2191), BWV 1001 (2241–2244) and BWV 1002 (2288, 2289, 2659). These movements are distinct from the separate accompanied violin study. This is a new transfer test for the project, independent of MusicNet's standard training partition.

Inputs for rendering are supplied pitches and annotated attack and release times, at a constant velocity. The CSV annotations come from score alignment. Use the [prior join eligibility rule](transitions.md), excluding boundaries outside [0.11, 89.89] seconds and any ambiguous overlap. Preserve each track, listing missing materials and tracks with no eligible pairs. **No access to the target WAVs until predictions for the whole panel are sealed.** The synthesis metrics are conditional on labels. They make no claim about note recognition.

## Decision rule

- Keep the same oscillator phases, per-note gesture draws and room-free signal in all conditions. Compare Context, a fixed central prediction, with independent stochastic joins and a model that propagates state across adjacent transitions in a phrase. Reset that state after a break. Fix the new motion model and an ensemble of 12 draws before scoring.
- Primary metric is the continuous ranked probability score (CRPS) of the actual rendered relative level curve in the central ±60 ms. For each point, compute mean absolute distance to the observation minus half the mean distance between all pairs of draws, including the diagonal. Average across times, transitions, tracks and finally the three works with equal weights at each stage. The deterministic control's CRPS is its mean absolute error. Lower is better. Retain the stochastic model as a predictive candidate only if it improves over Context on average and on at least two works.
- Secondary outcomes include the interquartile spread of level at the change, error for individual draws and CRPS on differences between adjacent boundary levels. The last measure checks whether conditioning on earlier transitions helps. Compare to independent draws directly. Do not claim that a better level distribution establishes better artistic judgment or perceptual indistinguishability.
- Keep the earlier *Night Ferry* renders intact and publish one new example with a fixed seed. A separate listening preference can guide future work.
