# External transfer · MusicNet violin and piano

## Locked design before decoding

Does the [KRAISLER duet classifier](duet.md) retain a pitch-and-player advantage on a different public collection? The primary comparison is **Fusion minus native grouping**. Include the supervised mixture-only control and separated sources alone as secondary diagnostics. Fixed code and local models are those of the previous duet study. No adaptation, threshold changes, choice of recording, or correction against MusicNet labels is allowed.

Use [MusicNet v1](https://zenodo.org/records/5120004) by John Thickstun, Zaid Harchaoui and Sham M. Kakade. Use all entries labeled `Accompanied Violin` in the official catalogue (SHA-256 `1308d938bafb594e3b0471f2bdda3630da352f881857f265f92114cf398de7ca`). Take exactly the first 40 seconds at 44,100 Hz, starting at sample zero with the recorded lead-in. Obtain audio prefixes and later CSV references from the [pinned mirror](https://huggingface.co/datasets/DreamyWanderer/MusicNet/tree/15078b3037afe83bdcacb9cea14232e4debffd2b). Archive membership is only a retrieval key. ID 2628 is in that mirror's test partition, all others below in train. This is a new transfer evaluation for this project, not MusicNet's standard test split. Exposure of pretrained acoustic models to MusicNet is unknown.

| Beethoven catalogue | Recording IDs |
| --- | --- |
| Op. 12 No. 1 | 2330 |
| Op. 12 No. 2 | 2420 |
| Op. 12 No. 3 | 2501, 2502 |
| Op. 23 | 2462, 2463, 2466 |
| Op. 30 No. 2 | 2570, 2571, 2572, 2573 |
| Op. 30 No. 3 | 2334, 2335, 2336, 2341, 2342 |
| Op. 47 | 2397, 2398 |
| Op. 96 | 2626, 2627, 2628, 2629 |

The eight KRAISLER training excerpts have no Beethoven scores in their score headers or credits. The KRAISLER development fold includes Beethoven Op. 24, which is absent here. These checks do not prove independence from pretraining or distinct performers. No label from these 22 recordings enters model fitting or selection.

## Information boundary and scoring

- Lock the protocol, normalized WAV hashes, model and source digests before prediction. Pass each transcriber only one anonymous WAV and the fixed two-instrument roster. Exclude all source IDs, work metadata and other recordings. Preserve each attempt and seal the entire set of predictions before fetching any reference CSV. Keep all media, labels, caches and weights local.
- Map MusicNet's one-based programs 1 and 41 to piano and violin. Score events whose onset lies in the half-open interval [0, 40) seconds. Clip both reference and estimated releases to the excerpt boundary. Do not shift, retune, align or time-warp against ground truth.
- Match one-to-one at exact pitch and player and within 100 ms. Report pitch-only, player-specific, 50 ms sensitivity and player-aware release F1 with an end tolerance of the larger of 50 ms and 20% of clipped duration. Report unison pairs recovered using the same definitions as the KRAISLER study. MusicNet uses aligned score labels, so release agreement is not a physical key-up measurement.
- Average each recording's F1 within its movement, each movement within its work, then weight the eight works equally. Report a paired percentile bootstrap interval over works using 20,000 draws and seed 6251. Show individual work changes, pooled counts and sensitivities to equal recording weights. Missing predictions count as zero. Report every unavailable recording or label explicitly and refrain from a complete-panel claim if any input cannot be graded. No written score claim follows from these attack metrics.
