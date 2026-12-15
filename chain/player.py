"""Player codes: the small vector that turns the shared voice into one particular player."""

from __future__ import annotations

import torch
from torch import nn

from .signal import Signal
from .stage import Stage, register


@register("player", "table")
class PlayerTable(Stage):
    """One learned code per player. Signal.player picks the row, row 0 when absent."""

    gives = ("code",)
    scope = "player"

    def __init__(self, dims=64, players=("player",)):
        super().__init__()
        self.players = list(players)
        self.table = nn.Parameter(torch.randn(len(self.players), dims) * 0.05)

    def forward(self, s: Signal) -> Signal:
        index = s.player
        if index is None:
            index = torch.zeros(1, dtype=torch.long, device=self.table.device)
        return s.with_(code=self.table[index])

    def newcomer(self, name="new"):
        """A table holding one unseen player, started at the average of the known ones."""
        fresh = PlayerTable(self.table.shape[1], [name])
        fresh.spec = {"use": "player/table", "dims": self.table.shape[1], "players": [name]}
        with torch.no_grad():
            fresh.table.copy_(self.table.mean(0, keepdim=True))
        return fresh.to(self.table.device)
