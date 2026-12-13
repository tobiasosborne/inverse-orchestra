# Echo desk

The Echo desk compares two possible returns within one recording of Haydn's Symphony No. 100 in G major, IV. Finale. Presto. It shows the attacks recovered in the two passages and cues the original concert audio or either local render. The score, page previews, and comparison are all drawn from the released automatic draft.

## Open and use

Run from the repository root with the project's Python environment and Poppler's `pdftotext` and `pdftocairo`.

```bash
python -m scripts.echo_desk --out outputs/echo-desk
```

Open `outputs/echo-desk/index.html` directly in a browser. The destination must be new or empty. The page links to the existing concert WAV, readback WAV, and attack-timed render through relative paths. Keep the source folders in their relative locations. Example links with bar locations use fragments such as `#phrase=2&pair=14`.

- Choose a proposed return and select a bar pair from the row of paired measure numbers. Use the whole-hypothesis range to play through a longer passage.
- Press **Space** to play or pause and **A** or **B** to switch occurrences. Switching preserves the written phase. Use **Left/Right** to select a bar pair and **L** to toggle alternating playback.
- Select a player in the attack table to cue the written onset on that side. The table shows onsets and durations in quarter notes. The pitch charts share a scale and clip held notes at the selected bar's end.
- Filter by player or toggle **Disagreements** to review all attacks. The score panel opens the corresponding conductor page and links to the selected player’s PDF when available.

## What the comparison measures

The desk uses the existing repeat hypotheses and the one-to-one alignment by equal concert pitch within 1/24 of written bar phase. It independently checks the returned IDs, pitch and tolerance, and requires every written attack in both bars to be accounted for once. It then displays discrepancies in desk, onset, duration, voice, detached articulation, and spelling. A provisional link shows the independent attack lists without matching labels or disagreement totals. The counts describe how the two recoveries compare. Evaluation against a written source would require a separate study.

| Draft measures A ↔ B | Supported bar links | Linked pitches | Same desk, onset and duration | Unpaired A | Unpaired B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–8 ↔ 9–16 | 8 / 8 | 89 | 26 | 40 | 36 |
| 17–57 ↔ 58–98 | 37 / 41 | 708 | 207 | 235 | 239 |

Voice, staccato and spelling can differ even when a pitch pair has the same desk, onset and duration. A portrait conductor page can contain several numbered systems. The desk labels page links according to the printed cue or page range that supports them.

## Timing and provenance

The builder checks the ledger, pinned publication audit, readback report, and attack-timed render seal. It uses the inferred clock for concert and attack-timed bar positions, and reconstructs the saved renderer's conductor clock for readback. The first pair begins at 0.82 s and 7.86 s in the concert WAV. Browser A/B switches map written ticks through each selected track's piecewise clock and play the WAV at its native speed. Humanized attacks, room sound and browser seek scheduling can shift what lies immediately around a boundary. The attack-timed render follows measured onsets while the navigation clock follows the draft.

The local build took about 15 seconds on one CPU worker. It produced 14 conductor-page images and approximately 2.1 MiB of desk assets. The WAVs remain in their original directories. Offline Chromium exercised decoding all three WAVs, intra-bar A/B seeks, alternating playback, provisional bars, and desktop and mobile layouts with zero remote requests. At 5/8 of the way through the first B bar, the expected cues were 8.410000 s in the concert WAV and 8.416296 s in readback. The browser reached both within 1 ms. The source credit is an ordinary link the reader can open separately.

Das Orchester Tsumugi / Takashi Inoue, Fukuoka Symphony Hall, 10 March 2024. IMSLP file 907152, CC BY 4.0. Transcriptions and renders by Inverse Orchestra. [IMSLP source](https://imslp.org/wiki/Symphony_No.100_%28Haydn%2C_Joseph%29)
