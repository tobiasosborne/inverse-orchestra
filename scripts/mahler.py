import sys
from pathlib import Path

from orchestra.transcribe import write_score

TITLE = "Gustav Mahler   ·   Symphony No. 2"
SUBTITLES = [
    "I. Allegro maestoso",
    "II. Andante moderato",
    "III. In ruhig fließender Bewegung",
    "IV. Urlicht",
    "V. Im Tempo des Scherzos",
]
CREDIT = "DuPage Symphony Orchestra   /   Barbara Schubert   /   Wheaton, 22 May 2004"
if __name__ == "__main__":
    for m in sys.argv[1:] or list("12345"):
        write_score(
            Path(f"runs/mahler/{m}.npz"), Path(f"outputs/{m}"), TITLE, SUBTITLES[int(m) - 1], CREDIT
        )
