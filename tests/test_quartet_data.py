from scripts.quartet_data import DEV, split


def test_split_keeps_entire_composition_together():
    def row(name, num, **kwargs):
        composer, catalog = name.split()
        return {
            "ID": num,
            "Composer": composer,
            "Catalog No.": catalog,
            "Chords": "No",
            "Clef Change": "No",
            **kwargs,
        }

    dev = [row(work, str(i)) for i, work in enumerate(sorted(DEV))]
    data = split(
        dev
        + [
            row("Mozart K465", "1-0"),
            row("Mozart K465", "2-1"),
            row("Brahms OP51", "3-0"),
            row("Brahms OP51", "4-0", Chords="Yes"),
        ],
        {"0", "1", "2", "1-0"},
    )
    assert [q["id"] for q in data["train"]] == ["1-0", "2-1"]
    assert {q["work"] for q in data["dev"]} == DEV
    assert data["test"] == [{"id": "3-0", "work": "Brahms OP51"}]
