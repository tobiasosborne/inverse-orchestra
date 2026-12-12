# Four Chorales for Wind Quartet

> Historical run · [Study index](README.md) · Files under `outputs/`, `weights/` and `runs/` are local artifacts.

## Scope of the edition

The publication stage takes an audio-derived score and makes one rhythmic reading for all players. The main ensemble is oboe, B-flat clarinet, horn in F and trombone. Three further mixes replace different players. Titles and melody credits come from the [dataset catalogue](https://www.audiolabs-erlangen.de/resources/MIR/2025-ChoraleBricks) and enter only at publication. The Bach input uses the waveform alone. Other pieces use the waveform, an unordered list of instrument names and a timbre library trained on two different chorales with some of the same performers. Each mix is transcribed independently. No reference file is read by the publisher.

The musical editor in [interpret.py](../../orchestra/interpret.py) considers different pulses, separates breaths from ordinary timing, follows the meter and phase of successive phrases, and uses matching passages in the same take to check candidate notes. The [edition code](../../edition/phrasing.py) proportions rests under a slowed pulse, chooses a key signature, and places barlines relative to returns and cadences. [Intonation analysis](../../edition/intonation.py) can revise a pitch when it lies near a semitone boundary and a recurring chord supports just one alternate reading. Each such change is retained with the original pitch and supporting timestamps in the decision record. The editor uses musical rules, search and acoustic measurements. The subagent wrote and tested a reusable interpretation stage. There is no live language model required at playback or transcription time.

All parts share an event timeline. MusicXML and LilyPond use the same duration, tie, beaming and spelling decisions. The PDF leaves carry the respective key and transposition, tempo, system numbers and performance holds. MIDI sounds at concert pitch and follows the inferred pulse, with velocities estimated from the ensemble envelope. MIDI uses a relative major signature for Dorian because it only has major and minor key fields. The MusicXML explicitly marks the mode. Players choose dynamics and articulations.

## Results and limitations

These are development results. The reference stayed outside inference. The first interpretation was evaluated before later editorial work. The release, modal signature, cadential barring and ambiguous-intonation policies were developed with knowledge of those differences. They carry no guarantee on unseen scores. No piece names, per-note fixes or preset bar sequences enter those policies.

| Material | Written rhythm including measure and position | Also correct pitch and spelling | Full edition agreement |
|---|---:|---:|---|
| Bach | 214/214 | 214/214 | Yes |
| Crüger, two mixes | 442/442 | 441/442 | No |
| Drese, two mixes | 296/296 | 296/296 | No |
| Gesius, two mixes | 422/422 | 422/422 | No |

The seven mixes recover the full sequence of meters, lengths and pickups and the player on each line. These counts use per-staff one-to-one comparisons of merged note attacks at rational notated positions, with no time tolerance. The flute and tuba references use the octave in which the source tracks were performed. Full agreement additionally requires exact fermatas, key signatures, grid and no extra notes. The unchanged standalone checker also passes Bach. The other editions retain editorial fermatas. Drese is set in G major with a one-sharp signature where the supplied score uses local accidentals. Crüger has one substantive pitch difference, at 30.86 seconds in the main mix. The source setting gives D3 for the trombone at bar 10, beat 4. The performance annotation measures 174.916 Hz. The part retains F3. The other mix has D2 in the tuba.

For the three semitone reinterpretations the decisions include two takes of the same Gesius trombone performance. Thus these are not independent samples. This is a specialist decoder for relatively continuous, ordered lines with one distinct instrument per desk. It does not solve arbitrary divisi, unaccompanied entrances, complex subdivisions or large orchestras. Publication targets short works fitting on a single A4 page per player. Printed scores have been checked computationally and visually. An independent player reading and commercial clearance have not taken place.

### Additional Telemann experiment

The fresh mix uses oboe, clarinet, horn and tuba. The initial frozen decoder rejected a short bass overlap. After allowing a still-sounding note to continue when every other assignment would cross players, we froze the first complete MusicXML before fetching its score. It had 240 of 241 pitches in player order but chose 3/4. Only 34 events matched simultaneously in pitch, part, written bar, position and duration. The first MusicXML (`runs/press/reserve-proof/Concert-score.musicxml`) and first comparison (`runs/press/reserve-audit.json`) are preserved.

After grading, a shared-meter vote gave short phrases equal influence with long refrains. A repeated passage could now support an alternative when both acoustic estimates were stronger, with the comparison stopping at a phrase boundary. The revised 4/4 study matches all 241 attacks in rhythm, pitch and spelling. Eight fermata differences remain. It is now a development case. Re-running these changes left all seven earlier written scores unchanged.

## Attribution

Stefan Balke, Axel Berndt and Meinard Müller, [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260), 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Research paper](https://doi.org/10.5334/tismir.252). Source tracks were mixed, analyzed and re-engraved. Scores, labels and annotations supplied for testing are segregated from prediction. The books and new MusicXML files include source credits. The acoustic models are [Dettato](https://github.com/kobimusic/dettato) and [Beat This!](https://github.com/CPJKU/beat_this). See each project’s training-data and licensing notes for commercial review.

Reproduction is documented in the [evaluation protocol](../evaluation.md).
