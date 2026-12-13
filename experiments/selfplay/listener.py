"""A portable calibration of the five-view acoustic proposals from one anonymous mix."""

import hashlib
import json
from io import BytesIO

import numpy as np

from .acoustic import describe, numeric
from .front import fixed
from .head import design, probability, relabel, retune, thresholded
from .motion import modulation
from .palette import compare

VERSION = "inverse-orchestra/selfplay-1"


def features(path, e, bank):
    harmonic, stereo = describe(path, e.meta)
    return {
        "numeric": numeric(e),
        "harmonic": harmonic,
        "stereo": stereo,
        "templates": compare(e.meta, harmonic, bank),
        "motion": modulation(path, e.meta),
    }


class Calibrator:
    def __init__(self, path, digest):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unverified listener")
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            spec = json.loads(str(archive["spec"]))
            if spec["version"] != VERSION:
                raise ValueError("Unknown format")
            self.palette = archive["palette"]
            self.heads = spec["heads"]
            self.cut = spec["cut"]
            self.states = {
                name: {
                    k: archive[name + "_" + k]
                    for k in ("mean", "scale", "w1", "b1", "w2", "b2", "w3", "b3")
                }
                for name in self.heads
            }

    def listen(self, path, e, env, drums):
        x = features(path, e, self.palette)
        original = fixed(e, env, drums)
        result = {"single": original, "cut": retune(e, self.cut, drums)}
        for name, control in self.heads.items():
            scores = probability(design(x, control["inputs"]), self.states[name])
            result[name] = thresholded(e, scores, control["cut"], drums)
            if name == "pooled":
                result["replace"] = relabel(e, original, scores)
        return result
