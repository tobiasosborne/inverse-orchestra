"""Grade ties carried into independent voices in a four-staff Humdrum score."""

from fractions import Fraction

from .quartet_reference import NAMES, Spine, empty, paths, pitch


def split(tokens, spines, following):
    """Route each open pitch to the unique child continuing it after a split."""
    out = []
    if any(v not in ("*", "*^") for v in tokens):
        raise ValueError("Mixed path directives at split")
    if len(following) != len(tokens) + tokens.count("*^"):
        raise ValueError("Missing simultaneous child attacks")
    for marker, source in zip(tokens, spines, strict=True):
        if marker != "*^":
            out.append(source)
            continue
        if source is None:
            raise ValueError("Expected a pitched voice")
        children = [Spine(source.staff, source.time) for _ in range(2)]
        if source.ties:
            for tone, idx in source.ties.items():
                dest = [
                    k
                    for k in range(2)
                    for n in following[len(out) + k].split()
                    if ("]" in n or "_" in n) and pitch(n) == tone
                ]
                if len(dest) != 1:
                    raise ValueError("Missing or ambiguous tie after voice split")
                children[dest[0]].ties[tone] = idx
        out.extend(children)
    return out


def read(path):
    """Preserve the historical reader for ordinary files, including its existing seals."""
    from .quartet_reference import read as old

    try:
        return old(path)
    except ValueError as exc:
        if str(exc) != "Unsupported split across a tie":
            raise
    rows = [
        line.split("\t")
        for line in path.read_text().splitlines()
        if line and not line.startswith("!")
    ]
    staves = next(row for row in rows if any(s.startswith("*staff") for s in row))
    spines = [
        Spine(NAMES[int(staves[i][6:]) - 1]) if k == "**kern" else None
        for i, k in enumerate(rows[0])
    ]
    if sorted(s.staff for s in spines if s) != sorted(NAMES):
        raise ValueError("Expected four pitched staves")
    result = {name: empty() for name in NAMES}
    bar = Fraction(0)
    meter = key = None
    for i, tokens in enumerate(rows[1:], 1):
        if len(tokens) != len(spines):
            raise ValueError("Invalid spine count")
        if tokens[0].startswith(("=", "*-")):
            ends = {s.time for s in spines if s}
            if len(ends) != 1 or not meter or key is None:
                raise ValueError("Inconsistent measure")
            end = ends.pop()
            if end > bar:
                for t in result.values():
                    t["bars"].append((meter, key, end - bar))
                bar = end
        elif tokens[0].startswith("*"):
            for tok in tokens:
                if tok.startswith("*M") and "/" in tok:
                    meter = tok[2:]
                if tok.startswith("*k["):
                    key = tok.count("#") - tok.count("-")
            if "*^" in tokens:
                following = next(r for r in rows[i + 1 :] if not r[0].startswith(("*", "=")))
                spines = split(tokens, spines, following)
            else:
                spines = paths(tokens, spines)
        else:
            for tok, s in zip(tokens, spines, strict=True):
                if s:
                    s.advance(tok, result[s.staff], bar)
    for s in spines:
        if s and s.time != bar:
            raise ValueError("Missing closing bar")
        if s and s.ties:
            result[s.staff]["clipped_tie"] = True
    return result
