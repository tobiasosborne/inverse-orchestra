# First Winterreise forecasts

At revision `15b56e85c6612c67841f17e085be080098a88d2b`,
all ten [declared methods](lied-decision.md) forecast every frame of the
14 anonymous recordings. The data stage acquired only the requested
waveforms. The prediction stage ran on CUDA. Its audit checked the
file digests, method inventory, frame coverage, finite values, disjoint
events and exact agreement between notes and frames for every path
decoder. No held audio-note annotation has been requested yet.

| First record | SHA-256 |
| --- | --- |
| `runs/lied/audio/seal.json` | `ae7f49c68735ae3b2e2b7fee302ae957aa192f8759943d821e01f751277b0c11` |
| `outputs/lied/first/freeze.json` | `25765820a6d53d0b9bef56110eafc00ce5d1472818895214fab6e8499f0746a0` |
| `outputs/lied/first/seal.json` | `d04b29d24e7ea82bfc76468fd6c1e68a14796e0c94a47955d6a09d59883333ca` |

Retain these original files and report all comparisons. Any model change
informed by subsequent grading is development work.
