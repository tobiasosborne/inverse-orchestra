"""Inspect the Git index. Run after staging and before publishing a commit."""

import subprocess
import sys
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args])


def problems():
    # Use this project's rules only. A maintainer's global ignore patterns
    # should never determine whether a commit passes in CI.
    blocked = git("ls-files", "-ci", "--exclude-from=.gitignore", "-z")
    for path in blocked.split(b"\0"):
        if path:
            yield f"Ignored file tracked by Git: {path.decode(errors='replace')}"
    entries = git("ls-files", "--stage", "-z").split(b"\0")
    scanned = set()
    for entry in entries:
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, digest, stage = meta.decode().split()
        path = name.decode(errors="replace")
        if mode not in {"100644", "100755"} or stage != "0":
            yield f"Expected an ordinary, resolved source file: {path}"
            continue
        if digest in scanned:
            continue
        scanned.add(digest)
        if int(git("cat-file", "-s", digest)) > 1024 * 1024:
            yield f"File exceeds the 1 MiB source budget: {path}"
            continue
        blob = git("cat-file", "blob", digest)
        try:
            blob.decode("utf-8")
        except UnicodeDecodeError:
            yield f"Non-UTF-8 file: {path}"
            continue
        if b"\0" in blob or blob.startswith(b"version https://git-lfs.github.com/spec/"):
            yield f"Binary or LFS object: {path}"


def main():
    if not Path(".gitignore").is_file() or git("rev-parse", "--show-prefix").strip():
        sys.exit("Run this command from the root of the repository.")
    found = list(problems())
    if found:
        sys.exit("\n".join(found))
    print("Index contains only small UTF-8 files outside the project exclusions.")


if __name__ == "__main__":
    main()
