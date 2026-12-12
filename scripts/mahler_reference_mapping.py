"""Build an explicit section projection for a sealed concert MusicXML prediction."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.mahler_reference_grade import digest, resolve_parts

# Section labels are exact. A chair suffix is a Roman numeral or a decimal
# ordinal. There is no fuzzy matching or assignment based on pitches.
CHAIR_SUFFIX = re.compile(r"^(.*) (I|II|III|IV|V|VI|VII|VIII|[1-9][0-9]*)$")


def section_mapping(xml_path, section_map):
    root = ET.parse(xml_path).getroot()
    if root.tag != "score-partwise":
        raise ValueError("only score-partwise MusicXML is supported")
    targets = set(section_map.values())
    prediction = {}
    for p in root.findall("./part-list/score-part"):
        ident, name = p.get("id"), p.findtext("part-name") or ""
        suffix = CHAIR_SUFFIX.fullmatch(name)
        target = name if name in targets else (suffix.group(1) if suffix else None)
        if target in targets:
            prediction[ident] = target
    resolve_parts(root, prediction)
    return {"prediction_part_map": prediction, "reference_section_map": section_map}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction", required=True)
    p.add_argument("--prediction-sha256", required=True)
    p.add_argument("--sections", required=True, help="JSON with reference_section_map")
    p.add_argument("--sections-sha256", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    for path, want in ((a.prediction, a.prediction_sha256), (a.sections, a.sections_sha256)):
        if digest(path) != want.lower():
            raise ValueError(f"SHA-256 mismatch: {path}")
    section_map = json.loads(Path(a.sections).read_text())["reference_section_map"]
    result = section_mapping(a.prediction, section_map)
    with Path(a.output).open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
