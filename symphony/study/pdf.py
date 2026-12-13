"""Use the published PDF itself for local printed navigation points."""

import re
import subprocess
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

_NUMBER = rb"(-?[0-9]+(?:\.[0-9]+)?)"
_PAGE = re.compile(rb'<page width="' + _NUMBER + rb'" height="' + _NUMBER + rb'">')
_WORD = re.compile(
    rb'<word xMin="'
    + _NUMBER
    + rb'" yMin="'
    + _NUMBER
    + rb'" xMax="'
    + _NUMBER
    + rb'" yMax="'
    + _NUMBER
    + rb'">([0-9]{1,6})</word>'
)


@dataclass(frozen=True)
class Number:
    page: int
    label: int
    box: tuple[float, float, float, float]

    @property
    def y(self):
        return self.box[1]

    @property
    def height(self):
        return self.box[3] - self.box[1]


@dataclass(frozen=True)
class PrintedPage:
    width: float
    height: float
    numbers: tuple[Number, ...]


@dataclass(frozen=True)
class Anchor:
    page: int
    bar: int
    box: tuple[float, float, float, float]
    kind: str


def parse_boxes(lines):
    """Parse only page sizes and plain numbers from Poppler's bbox XHTML."""
    pages = []
    numbers = []
    width = height = 0.0
    for line in lines:
        page = _PAGE.search(line)
        if page:
            if width:
                pages.append(PrintedPage(width, height, tuple(numbers)))
            width, height = map(float, page.groups())
            if width <= 0 or height <= 0:
                raise ValueError("Invalid PDF page dimensions")
            numbers = []
        if not width:
            continue
        word = _WORD.search(line)
        if word:
            x0, y0, x1, y1 = map(float, word.groups()[:4])
            if 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height:
                numbers.append(
                    Number(
                        len(pages), int(word[5]), (x0 / width, y0 / height, x1 / width, y1 / height)
                    )
                )
    if width:
        pages.append(PrintedPage(width, height, tuple(numbers)))
    if not pages:
        raise ValueError("Poppler returned no PDF pages")
    return tuple(pages)


def read_boxes(path, temp_parent):
    """Keep transient PDF text on disk and reserve memory for numerical text boxes."""
    with TemporaryDirectory(prefix="text-", dir=temp_parent) as temp:
        text = Path(temp) / "boxes.xhtml"
        subprocess.run(
            ["pdftotext", "-cropbox", "-bbox", str(path.resolve()), str(text)],
            check=True,
            capture_output=True,
            timeout=180,
        )
        with text.open("rb") as stream:
            return parse_boxes(stream)


def _increasing(words):
    """Find a monotone sequence in physical page and system order."""
    words = sorted(words, key=lambda x: (x.page, x.y, x.box[0]))
    tails, ending, parents = [], [], []
    for i, word in enumerate(words):
        j = bisect_left(tails, word.label)
        prior = ending[j - 1] if j else -1
        parents.append(prior)
        if j == len(tails):
            tails.append(word.label)
            ending.append(i)
        elif word.label < tails[j]:
            tails[j] = word.label
            ending[j] = i
    result = []
    pos = ending[-1] if ending else -1
    while pos >= 0:
        result.append(words[pos])
        pos = parents[pos]
    return tuple(reversed(result))


def _system_numbers(pages, labels, trusted):
    columns = defaultdict(list)
    for page in pages:
        for n in page.numbers:
            x0, y0, x1, _ = n.box
            if (
                n.label in labels
                and 0.045 <= x0 <= 0.17
                and 0.05 <= x1 <= 0.18
                and 0.046 <= y0 <= 0.91
                and 0.004 <= n.height <= 0.015
            ):
                columns[round(x1 * 500), round(n.height * 500)].append(n)
    chains = [_increasing(words) for words in columns.values()]
    if not chains:
        return ()
    best = max(
        chains,
        key=lambda chain: (
            len(chain),
            len({n.page for n in chain}),
            sum(0.055 <= n.y < 0.15 for n in chain),
        ),
    )
    two_page_book = (
        trusted and len(pages) == 2 and len(best) == 1 and best[0].page == 1 and best[0].y < 0.15
    )
    return best if len(best) >= (2 if trusted else 3) or two_page_book else ()


def _rehearsal_words(pages, systems, first_label, last_label, interval):
    if not systems or not interval:
        return ()
    numbers = set(range(1 + interval, last_label + 1, interval))
    expected_height = median(n.height for n in systems)
    preferred = defaultdict(list)
    for page in pages:
        for n in page.numbers:
            if (
                n.label in numbers
                and 0.13 <= n.box[0] <= 0.92
                and n.y > 0.049
                and 1.06 * expected_height <= n.height <= 1.26 * expected_height
            ):
                preferred[n.label].append(n)
    system_positions = [(n.page, n.y) for n in systems]
    rehearsals = []
    for label, words in preferred.items():
        suitable = []
        for word in words:
            # Rehearsal marks sit slightly above the system's left bar number.
            i = bisect_left(system_positions, (word.page, word.y + 0.024)) - 1
            previous = systems[i] if i >= 0 else None
            following = systems[i + 1] if i + 1 < len(systems) else None
            start = previous.label if previous else first_label
            stop = following.label if following else last_label + 1
            near = (
                previous is not None
                and previous.page == word.page
                and -0.024 <= word.y - previous.y <= 0.036
            )
            if near and start <= label < stop:
                suitable.append(word)
        if len(suitable) == 1:
            rehearsals.extend(suitable)
    return tuple(rehearsals)


def map_pages(pages, labels, *, verified=False, rehearsal_interval=None):
    """Return page ranges and written-bar destinations, with labelled evidence."""
    label_index = {label: i for i, label in enumerate(labels)}
    if not labels or len(label_index) != len(labels):
        raise ValueError("Expected distinct draft bar labels")
    systems = _system_numbers(pages, label_index, verified)
    rehearsals = _rehearsal_words(
        pages, systems, labels[0], labels[-1], rehearsal_interval if verified else None
    )
    anchors = [
        Anchor(n.page, label_index[n.label], n.box, kind)
        for kind, selection in (("system", systems), ("rehearsal", rehearsals))
        for n in selection
    ]
    by_page = defaultdict(list)
    for anchor in anchors:
        by_page[anchor.page].append(anchor)
    page_starts = {0: 0} if verified else {}
    for n in systems:
        if n.y <= 0.15:
            page_starts.setdefault(n.page, label_index[n.label])
    resolved = [None] * len(labels)
    entries = []
    for page, printed in enumerate(pages):
        marks = sorted(by_page[page], key=lambda x: (x.bar, x.kind != "system"))
        start = page_starts.get(page)
        stop = page_starts.get(page + 1)
        if page == len(pages) - 1 and verified:
            stop = len(labels)
        if start is not None and stop is not None and start < stop:
            for bar in range(start, stop):
                resolved[bar] = {"page": page, "kind": "range"}
        elif len(marks) >= 2:
            for bar in range(marks[0].bar, marks[-1].bar + 1):
                resolved[bar] = {"page": page, "kind": "between"}
        if start == 0 or (start is not None and resolved[start] is None):
            resolved[start] = {"page": page, "kind": "opening" if start == 0 else "range"}
        entries.append(
            {
                "width": printed.width,
                "height": printed.height,
                "start": start,
                "stop": stop if start is not None else None,
                "anchors": [
                    {"bar": mark.bar, "kind": mark.kind, "box": [round(x, 6) for x in mark.box]}
                    for mark in marks
                ],
            }
        )
    for anchor in anchors:
        if (
            anchor.kind == "system"
            or resolved[anchor.bar] is None
            or resolved[anchor.bar]["kind"] not in ("system", "rehearsal")
        ):
            resolved[anchor.bar] = {"page": anchor.page, "kind": anchor.kind}
    return {
        "pages": entries,
        "bars": resolved,
        "systemLabels": len(systems),
        "rehearsalLabels": len(rehearsals),
    }


def rasterize(pdf, directory, scale):
    """Save grayscale PNGs of the actual score pages as offline browser assets."""
    directory.mkdir()
    subprocess.run(
        [
            "pdftocairo",
            "-cropbox",
            "-gray",
            "-png",
            "-scale-to",
            str(scale),
            str(pdf.resolve()),
            str((directory / "page").resolve()),
        ],
        check=True,
        capture_output=True,
        timeout=360,
    )
    pages = sorted(directory.glob("page-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    if not pages:
        raise ValueError(f"No rendered pages for {pdf.name}")
    return tuple(pages)
