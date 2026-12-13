"""Fetch the declared training exercises only."""

from experiments.cantabile.source import HOME, acquire

if __name__ == "__main__":
    acquire(HOME / "train", False)
