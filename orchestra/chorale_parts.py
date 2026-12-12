"""Extra concert-pitch staves for wind ensembles, with approximate GM playback."""

from .parts import PARTS, Part

# Keep indices used by the orchestral checkpoints unchanged.
CATALOG = PARTS + [
    Part("Alto saxophone", "A. sax.", "Winds", 65, "treble", 49, 82),
    Part("Baritone saxophone", "Bar. sax.", "Winds", 67, "bass", 36, 70),
    Part("Bass clarinet", "B. cl.", "Winds", 71, "bass", 34, 79),
    Part("Flugelhorn", "Flgh.", "Brass", 56, "treble", 52, 82),
    Part("Baritone horn", "Bar. hn.", "Brass", 57, "bass", 34, 72),
    Part("English horn", "E. hn.", "Winds", 69, "treble", 52, 81),
]

# Closest available Dettato category. Several instruments share a category.
CATEGORIES = {
    "Alto saxophone": "alto_sax",
    "Baritone saxophone": "baritone_sax",
    "Bass clarinet": "clarinet",
    "Flugelhorn": "trumpet",
    "Baritone horn": "brass_section",
    "Horn": "french_horn",
}


def category(name):
    return CATEGORIES.get(name, name.lower().replace(" ", "_"))


# Distinct player identities share a MIDI program. Keep the orchestral
# section IDs above stable for the trained classifiers.
STRING_DESKS = {}
for k in (8, 9, 10):
    instrument = PARTS[k]
    for numeral in ("I", "II", "III", "IV"):
        STRING_DESKS[instrument.name, numeral] = len(CATALOG)
        CATALOG.append(
            Part(
                f"{instrument.name} {numeral}",
                f"{instrument.short} {numeral}",
                instrument.family,
                instrument.gm,
                instrument.clef,
                instrument.low,
                instrument.high,
            )
        )
