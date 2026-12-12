# Publishing a symphonic transcription

The publisher takes an immutable `symphony.score.Score` and delivers a concert-pitch conductor score, transposed player parts, two editable MusicXML editions, and two concert MIDI files. It uses the inferred score, its selected acoustic attacks, and its performance clock. The publisher leaves the input prediction file untouched and records the SHA-256 of the canonical score in `audit.json`.

## Reproduce an edition

Run from the repository root with the project's Python environment. The PDF step uses the LilyPond 2.25.12 wheel.

```bash
python -m scripts.symphony_publish publish runs/example/score.json outputs/example-edition \
  --title "Example symphonic movement" --subtitle "Andante" --workers 2 --part-musicxml
python -m scripts.symphony_publish audit runs/example/score.json outputs/example-edition
```

The command publishes to a new or empty directory and reopens every score and MIDI file before making it available. Use `--no-pdf` for batch notation export and `--no-sources` to omit the LilyPond source and diagnostic logs. The default uses two engraver processes and each file has a configurable timeout. The command accepts up to six workers. `--no-condense` keeps every chair visible in every conductor system.

| File | Contents |
| --- | --- |
| `conductor.pdf` | A3 concert-pitch conductor score, with orchestra-family brackets, chair labels, bar numbers, and rehearsal marks |
| `parts/SxxDxx.pdf` | A4 written-pitch player part identified by the original chair code |
| `concert.musicxml` | Literal sounding pitch, plain clefs for octave-transposing instruments, and no transpose fields |
| `written.musicxml` | Editable written pitch, signed written-to-sounding intervals, and each chair's written key |
| `score.mid` | Exact musical grid coordinates, piecewise tempo, meter and key. Time zero is the first score clock anchor. |
| `playback.mid` | Starts and releases of the selected acoustic attacks, measured from recording time zero. |
| `audit.json` | File hashes, source score hash, interval choices, independent audit counts, PDF page counts, and any typesetter warnings |

With `--part-musicxml`, each player also receives a written MusicXML file with multimeasure rest annotations. Those files retain the underlying numbered measures and exact durations. The printed part compresses compatible silent runs while keeping meter changes, key changes, tempos, and rehearsal marks visible. Longer parts with silent runs use LilyPond's page-turn layout. The conductor prints every chair on the first system and can omit empty staves from later systems. [LilyPond page-turn layout](https://lilypond.org/doc/v2.25/Documentation/notation/page-breaking)

## Editorial choices

Clarinet and trumpet default to B-flat, horn to F, piccolo sounds an octave above the written part, and double bass sounds an octave below. The input roster records section and desk. The edition can specify instrument variants chair by chair. For example, `--transpose 'S02D01=-2,-3,0,in A'` gives the first clarinet an A instrument. The three integers specify diatonic steps, chromatic semitones, and octaves from written to sounding pitch. Written keys outside seven sharps or flats use their enharmonic equivalent. Ties keep the attack's spelling across a key change.

`spell_concert(pitch, fifths, mode)` returns a deterministic step, alter and octave. The engraver and MusicXML writer use the same policy. The PDF can choose a conventional alternate clef for a sustained change of register. MusicXML uses the chair's catalog clef so editors can choose their own clef and system breaks. The clock yields a few readable metronome marks, with the full map recorded in both MusicXML exports and the score MIDI.

The source grid has 24 divisions per quarter. The notation uses ordinary durations, dotted values, ties, and local 3:2 tuplets down to the finest grid cell. Partial first and final measures have their actual extents. A boundary between chord tones, voices, or players stays explicit through the writer. General MIDI percussion keeps its key as an unpitched instrument identity. Pitches requiring a MusicXML octave outside 0–9 raise an explicit export error. The source supplies a detached flag, and the publisher engraves its staccato at the attack. Further expressive marks require evidence beyond this score representation. [MusicXML pitch and octave](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/octave/) · [LilyPond multimeasure rests](https://lilypond.org/doc/v2.25/Documentation/notation/writing-parts)

## Independent checks

The XML reader measures cursor movement, reconstructs chord positions and individual tie chains, then compares each attack by chair, voice, bar, rational in-bar onset, duration, spelling, and staccato. It separately checks the roster, bar lengths, partial-measure flags, key, meter, transposition, tempo anchors, and tuplet values. The test mutations include a desk reassignment, a voice reassignment, a wrong bar number, an enharmonic respelling at the same sounding pitch, and an octave offset that compensates for changed written pitch.

The MIDI reader pairs note-ons and note-offs within each track, checks the instrument program and unique port/channel route, and compares each selected attack by chair, pitch, velocity, onset and release. A separate acoustic overlap track carries an additional channel when repeated pitches within a chair would otherwise share an active note. Score MIDI timing uses the MIDI format's microseconds-per-quarter resolution. Acoustic MIDI rounds to 1/19,200 second and preserves a minimum duration of one tick. MIDI carries chair identity through the tracks. Voice identity is checked in MusicXML.

The PDF check independently opens each file and checks the paper size, readable pages and part identity in metadata. Visual review uses rasterized pages. These checks cover semantic export fidelity. The inference grade still comes from the separate evaluation protocol. [Evaluation protocol](../evaluation.md)

## Scale check

The deterministic control contains 30,000 attacks, 25 players and 197 measures. It exercises changing signatures and keys, multiple desks, chords, polyphony, metric tuplets, quiet runs and pitch-dependent transposition. It uses no source recordings or reference scores.

```bash
python -m scripts.symphony_publish_fixture runs/engraving/stress-30000.json
/usr/bin/time -v python -m scripts.symphony_publish publish \
  runs/engraving/stress-30000.json outputs/engraving/stress-30000 \
  --title "Symphonic publication study" --subtitle "Deterministic 30,000-attack fixture" --workers 2
```

On the CPU control run, the two MusicXML files and two MIDI files each passed 30,000-attack audits. The score had 393 tempo anchors. Maximum clock error was 1.4 µs for score MIDI and 26 µs for acoustic MIDI. The full edition took 64 seconds with two engraving workers, reached 1.44 GiB maximum reported resident memory for a process, and occupied 25.1 MiB on disk. LilyPond reported no warnings across a 55-page conductor score and 25 parts of four to five pages each.

The first audio-derived study draft of Mahler II also passed the export round trip. It contains 8,746 written attacks, 302 measures and 21 chairs. It rendered in 34 seconds using two LilyPond workers, producing a 35-page conductor PDF and 64 pages of parts. Visual checks covered the opening, quiet systems with omitted staves, dense passages, the closing page, and selected string and clarinet part pages. These results measure the publisher's fidelity to the draft score.
