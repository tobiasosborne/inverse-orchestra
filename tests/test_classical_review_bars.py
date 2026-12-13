"""A synthetic staff grid verifies only line-projection mechanics."""

from PIL import Image, ImageDraw

from scripts.classical_review_bars import candidates


def test_finds_strong_verticals_without_treating_short_stem_as_bar(tmp_path):
    image = Image.new("L", (220, 180), "white")
    draw = ImageDraw.Draw(image)
    for y in (30, 35, 40, 45, 50, 90, 95, 100, 105, 110):
        draw.line((0, y, 219, y), fill=0, width=1)
    for x in (50, 100, 150, 200):
        draw.line((x, 15, x, 165), fill=0, width=1)
    draw.line((75, 35, 75, 60), fill=0, width=1)
    path = tmp_path / "grid.png"
    image.save(path)
    found = candidates(path, (0, 1), 3, 160, 10, 20, 90, 10, 2)
    assert len(found) == 4
    assert all(any(abs(a - b) <= 1 for a in found) for b in (50, 100, 150, 200))
