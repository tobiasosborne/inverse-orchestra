# Full-movement clock challenge

This is a second audio-only development pass following the preserved orchestral draft. The output is a written time map. Keep all predictions, including the first pass, before requesting a comparison with an independent alignment.

## Input and information boundary

Use the DuPage performance's anonymous mixture beat and downbeat logits and its amplitude envelope at 50 Hz. Use only start and end seconds, MIDI pitch and section from the previously sealed joint attack ledger. Repeat with the single-pass detections as a sensitivity check. The earlier downbeat predictions are available for diagnosis and comparison. Inference recomputes all clock hypotheses from the acoustic evidence. No score, timing alignment, work identity, key, title, known meter, reference count or other recording enters the reader.

The input audio digest is `16f9e387236d87991eef900f444cb7ae5e8d109ef4cc0a5d75c2caefd2558035`. Verify it against the waveform and the listening cache. The preceding prediction seal is `75838557f78e2ad1299107eaa2aa83ddd1110908c135af39da310e9aeb83aa54`. Verify the specific attack ledgers against that seal. This follow-up was informed by inspection of pulse periodicity, repeating phrases and uncertain passages in the recording. The KRAISLER panel and BSED development split are exposed controls.

## Choice and assessment

Choose **the top-ranked joint clock** as the only primary reading. Save its JSON representation, up to eight ranked candidates per input and the evidence diagnostics before assessment. Candidates can differ in subdivision interpretation, opening phase or local bar count. The previously frozen concert score remains unchanged.

Use high-confidence downbeats shared by several pulse trackers as phrase boundaries. On each span rank distinct pulse counts by beat and downbeat fit, local subdivision fit, recurring accents, temporal continuity and detector consensus. A second meter estimate guards large count changes. Use the same rule for every input. An alternative may diagnose a failure but may never replace the sealed primary after grading.

For the independent assessment retain the absolute opening, count through rests and compare bar progression in time. Record downbeat timing, local slips, global drift, the first affected region and uncertainty where aligned labels are weak. If a separate notation interpretation has identical acoustic barlines, report that ambiguity explicitly. Keep any research informed by that assessment separate.
