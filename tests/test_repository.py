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
    private_paths = [
        "weights/sections.npz",
        "data/license.txt",
        "vendor/lib/main.py",
        "outputs/reference.csv",
        "take.wav",
        "clips/overhead.WAV",
        "score.xml",
        "params.bin",
        "piece.musicxml",
        "library.sf2",
        "secret.key",
        ".env.local",
    ]
    for name in private_paths:
        p = Path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("test")
    Path("hidden.txt").write_bytes(b"binary\x00data")
    subprocess.run(["git", "add", "-f", "."], check=True)
    Path("hidden.txt").write_text("replacement on disk")
    found = list(problems())
    assert len(found) == len(private_paths) + 1
    assert all(f"Ignored file tracked by Git: {path}" in found for path in private_paths)
    assert any("hidden.txt" in msg for msg in found)
