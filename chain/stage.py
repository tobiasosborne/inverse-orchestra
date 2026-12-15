"""Stages, the registry that names them, and the containers that join them.

A stage is an nn.Module with forward(Signal) -> Signal. It states what it
`needs` and what it `gives`, and labels its parameters with a scope:

  shared       learned once from many players, frozen while adapting
  player       what makes one player sound like themselves
  recording    the room, microphone and mix of one recording
  performance  the control curves of one take

Adapting to a recording means fitting some scopes and freezing the rest.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import ClassVar

import torch
from torch import nn

from .signal import Signal

SCOPES = ("shared", "player", "recording", "performance")
REGISTRY: dict[tuple[str, str], type] = {}


def register(kind, name):
    def add(cls):
        if (kind, name) in REGISTRY and REGISTRY[kind, name].__module__ != cls.__module__:
            raise ValueError(f"{kind}/{name} is already registered")
        REGISTRY[kind, name] = cls
        cls.kind, cls.name = kind, name
        return cls

    return add


def discover():
    """Import every module in the package so dropping in a file is enough to register it."""
    root = Path(__file__).parent
    for folder in ("", "voices", "recipes"):
        prefix = __package__ + ("." + folder if folder else "")
        for m in pkgutil.iter_modules([str(root / folder)]):
            if not m.ispkg and m.name not in ("__main__", "bench", "corpus"):
                importlib.import_module(f"{prefix}.{m.name}")
    return REGISTRY


def build(spec, **overrides):
    """build("voice/additive", harmonics=60) or build({"use": "voice/additive", "harmonics": 60})."""
    spec = {"use": spec} if isinstance(spec, str) else dict(spec)
    spec.update(overrides)
    kind, name = spec.pop("use").split("/")
    if (kind, name) not in REGISTRY:
        discover()
    if (kind, name) not in REGISTRY:
        known = sorted(f"{k}/{n}" for k, n in REGISTRY)
        raise KeyError(f"No {kind}/{name}. Known: {', '.join(known)}")
    made = REGISTRY[kind, name](**spec)
    made.spec = {"use": f"{kind}/{name}", **spec}
    return made


class Stage(nn.Module):
    needs: tuple[str, ...] = ()
    gives: tuple[str, ...] = ()
    scope = "shared"
    scopes: ClassVar[dict[str, str]] = {}  # parameter name prefix -> scope, where it differs
    requires: tuple[str, ...] = ()  # local files without which the stage cannot run

    def scope_of(self, parameter):
        for prefix, scope in self.scopes.items():
            if parameter == prefix or parameter.startswith(prefix + "."):
                return scope
        return self.scope

    def prior(self):
        """Cost of implausible settings, added to every fit. Keeps unheard regions near the default."""
        return 0.0

    def forward(self, s: Signal) -> Signal:
        raise NotImplementedError


def _scoped(module, wanted, prefix=""):
    if isinstance(module, Stage):
        for name, p in module.named_parameters():
            if module.scope_of(name) in wanted:
                yield prefix + name, p
        return
    for name, child in module.named_children():
        yield from _scoped(child, wanted, f"{prefix}{name}.")


class _Scoped(nn.Module):
    def prior(self):
        return sum(m.prior() for m in self.modules() if isinstance(m, Stage))

    def named_in(self, *scopes):
        if bad := set(scopes) - set(SCOPES):
            raise ValueError(f"Unknown scopes {sorted(bad)}")
        return list(_scoped(self, scopes))

    def parameters_in(self, *scopes):
        return [p for _, p in self.named_in(*scopes)]

    def count(self, *scopes):
        return sum(p.numel() for p in self.parameters_in(*(scopes or SCOPES)))

    def only(self, *scopes):
        """Freeze everything, then free the named scopes. Returns their parameters."""
        self.requires_grad_(False)
        chosen = self.parameters_in(*scopes)
        for p in chosen:
            p.requires_grad_(True)
        return chosen


class Chain(_Scoped):
    """Named stages in order. Chain({"voice": "voice/additive", "room": {"use": "space/room"}})."""

    def __init__(self, stages, given=("notes", "f0", "loudness", "voicing", "player")):
        super().__init__()
        have = set(given)
        self.order = []
        for name, stage in stages.items():
            stage = stage if isinstance(stage, nn.Module) else build(stage)
            missing = set(stage.needs) - have
            if missing:
                raise ValueError(f"{name} needs {sorted(missing)}, which nothing before it gives")
            have |= set(stage.gives)
            self.order.append(name)
            self.add_module(name, stage)

    def forward(self, s: Signal, until=None) -> Signal:
        for name in self.order:
            s = getattr(self, name)(s)
            if name == until:
                break
        return s

    def swap(self, **stages):
        """A new chain sharing every stage except the ones replaced."""
        merged = {n: stages.get(n, getattr(self, n)) for n in self.order}
        merged.update({n: s for n, s in stages.items() if n not in merged})
        return Chain({n: s for n, s in merged.items() if s is not None})

    @property
    def spec(self):
        return {name: getattr(self, name).spec for name in self.order}


class Ensemble(_Scoped):
    """Several chains summed, then an optional master chain on the mix."""

    def __init__(self, parts, master=None):
        super().__init__()
        self.parts = nn.ModuleDict(
            {k: v if isinstance(v, nn.Module) else Chain(v) for k, v in parts.items()}
        )
        self.master = master if master is None or isinstance(master, nn.Module) else Chain(master)

    def forward(self, signals: dict[str, Signal]) -> Signal:
        stems = {name: self.parts[name](signals[name]).audio for name in self.parts}
        channels = max(x.shape[1] for x in stems.values())
        mix = sum(x.expand(-1, channels, -1) for x in stems.values())
        out = Signal(audio=mix, extra={"stems": stems})
        return out if self.master is None else self.master(out)

    @property
    def spec(self):
        return {
            "parts": {k: v.spec for k, v in self.parts.items()},
            "master": self.master.spec if self.master is not None else None,
        }


def save(chain, path, **notes):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"spec": chain.spec, "state": chain.state_dict(), "notes": notes}, path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    spec = d["spec"]
    made = Ensemble(**spec) if set(spec) == {"parts", "master"} else Chain(spec)
    made.load_state_dict(d["state"])
    made.notes = d["notes"]
    return made.to(device)
