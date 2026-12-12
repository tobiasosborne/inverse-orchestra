"""A public checkout must be testable with no private research material."""

import subprocess
from pathlib import Path

from scripts.check_repository import problems


def test_index_checks_staged_content_and_ignores(tmp_path, monkeypatch):
    rules = Path(".gitignore").read_text()
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    Path(".gitignore").write_text(rules)
    Path("example.py").write_text("print('tone')\n")
    subprocess.run(["git", "add", ".gitignore", "example.py"], check=True)
    assert not list(problems())
    for name in [
        "weights/sections.npz",
        "data/license.txt",
        "vendor/lib/main.py",
        "outputs/reference.csv",
        "take.wav",
        "piece.musicxml",
        "library.sf2",
        "secret.key",
        ".env.local",
    ]:
        p = Path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("test")
    Path("hidden.txt").write_bytes(b"binary\x00data")
    subprocess.run(["git", "add", "-f", "."], check=True)
    Path("hidden.txt").write_text("replacement on disk")
    found = list(problems())
    assert len(found) == 10
    assert any("hidden.txt" in msg for msg in found)
