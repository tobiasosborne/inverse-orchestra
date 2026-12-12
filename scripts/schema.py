"""Validate all movement files with the W3C MusicXML 4.0 schema."""

from pathlib import Path

from lxml import etree

from .fetch import download


def main():
    folder = Path("runs/schema")
    for name in ("xml.xsd", "xlink.xsd", "musicxml.xsd"):
        download(
            "https://raw.githubusercontent.com/w3c/musicxml/v4.0/schema/" + name, folder / name
        )
    source = folder / "musicxml.xsd"
    text = source.read_bytes().replace(b"http://www.musicxml.org/xsd/", b"")
    xsd = etree.XMLSchema(etree.fromstring(text, base_url=source.resolve().as_uri()))
    for i in range(1, 6):
        path = Path(f"outputs/{i}/score.musicxml")
        xsd.assertValid(etree.parse(path))
        print(path, "valid")


if __name__ == "__main__":
    main()
