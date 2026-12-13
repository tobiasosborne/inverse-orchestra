# The first complete orchestral transfer

This fixes the model choices for the [preselected movement](classical.md) before acquisition. The recording source is committed separately under SHA-256 `7eb6c16b7c1f7f570baad4131df7e20ba229a08096ce7575c729139a6b2c15d4`. No score or recording metadata belongs in the inference folder. The source preparer saw automatically returned search snippets as disclosed in the protocol.

## One primary prediction

Use **integrated**. Read the anonymous waveform with the [existing joint listener](../docs/research/orchestral-evidence.md) and unpitched channel. Use the highest ranked [long-form clock](../docs/research/longform.md). Allocate chairs by the general orchestral prior, preserving audible order on repeated keys. Enforce a 135 ms bound on written attack placement. Keep unplaced observations visible. Apply the fixed duration treatment in the [values study](../docs/research/values.md) and the repeated-contact rule from the [chamber study](../docs/research/chamber.md) without moving the onsets. Preserve the final written key and pitch spelling from the automatic exporter.

We chose this as the integrated research hypothesis. It has not demonstrated superiority across ensembles. The [URMP test](../docs/research/chamber-transfer.md) and the synthetic preflight identified clear risks in the pulse and written-unit decisions. Report the literal written grade on the covered print cells for this reading even if an alternative performs better. An ungradable primary, including an inability to read the print, must be reported explicitly.

## Matched alternatives

These are correlated comparisons using the same recording and acoustic front end. All retain the primary decisions except where specified.

| Name | Change |
| --- | --- |
| `legacy` | Use the earlier conductor and the earlier placement and length heuristics. |
| `earlier` | Use the earlier conductor with the new notation treatment. |
| `local` | Substitute the chamber pulse reader. |
| `untreated` | Keep the inferred clock and ordered placement, omitting both duration revisions. |
| `retimed` | Transfer detected holds to the fixed inventory without moving attacks. |
| `alternative` | Use the second detector, neutral tuning and the same clock. |
| `shorter` | Double the denominator and halve all clock coordinates in quarters, then redo notation. |
| `longer` | Halve the denominator and double clock coordinates in quarters, then redo notation. |
| `regroup` | Exchange supported equal-length signatures such as 2/2 and 4/4. Meters outside the table are unchanged. |

The last three leave barline times in seconds fixed. The [implementation](../symphony/movement.py) rejects unrepresentable clocks. Printed unit suggestions are advisory. Each variant keeps its own verified XML and MIDI, clock, attack ledger, placement decisions and evidence audit or failure record.

## Verification

The [planner](../scripts/movement_read.py) declares source code, model arrays, acoustic weights, window size, CUDA runtime, interpreter, virtual environment fingerprint, seeds and all ten prediction directories. The freeze checks the declared source code against the current commit. All installed regular environment files other than interpreter caches contribute to the runtime fingerprint. The launcher checks this immediately before and after the isolated worker. The runtime environment and the operating system can still affect floating-point results.

The [Linux launcher](../scripts/movement_isolate.py) uses Bubblewrap with private process, IPC and network namespaces. It mounts the declared code, model inputs and header-stripped PCM as individual read-only files alongside the installed environment and system libraries. The new cache and results directories are writable. It exposes no source manifest, grade, performance name or other recording. A start record prevents re-entry. The launcher preserves failures for uncompleted variants if the worker fails.

Before downloading the selected recording, rehearse with the original miniature, using its previously generated stereo take. The [rehearsal](../scripts/movement_rehearsal.py) uses a mocked source and real decoding, model isolation, all ten exports, a seal and independent MusicXML comparison. The first sandbox probe identified an unnecessary fetch-module import. Removing that import required no exposure to the reserved recording. The complete rehearsal succeeded on all ten branches in 29.82 seconds inside the worker. The primary recovered only 55 of 415 exact written attacks while predicting 531, including 16 bars of 3/4 where the source had three distinct meters over 24 bars. The legacy branch recovered 67 attacks. This confirms pipeline operation and a real meter failure on a changing synthetic score.

The section and part grades require independently reviewed source mappings. The predicted desk names come from the sealed assignments. The sample must state the total measure count and account for every scheduled part and bar as verified or omitted with a reason. The reference review binds its mapping digest. Neither the sample nor the grade report qualifies as its own printed source. The grade names its variant and only the primary literal reading qualifies as the main result. Preserve all sources and grades locally.
