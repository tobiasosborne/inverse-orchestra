"""Two reference points: the repository's present bank as it is, and the same model fitted to the player."""

from __future__ import annotations

import torch

from ..fit import fit
from ..signal import Signal
from ..stage import Chain, Ensemble, build, register


class Fitted:
    """Build a chain, fit the player and recording scopes, hand back the chain as the instrument."""

    scopes = ("player", "recording")
    steps = 600
    lr = 2e-2

    def chain(self, about):
        raise NotImplementedError

    def adapt(self, signal, audio, about):
        chain = self.chain(about).to(audio.device)
        self.parameters = {"adapted": sum(p.numel() for p in chain.parameters_in(*self.scopes))}
        voice = Chain({n: getattr(chain, n) for n in chain.order if n != "performer"})
        if self.steps:
            fit(voice, signal, audio, self.scopes, steps=self.steps, lr=self.lr)

        def play(s):
            # From notes alone the performer supplies the curves. Measured curves go straight to the voice.
            return (voice if s.f0 is not None else chain)(s).audio

        return play


@register("recipe", "additive")
class AdditiveRecipe(Fitted):
    about = (
        "Excitation, resonance and breath fitted from scratch to 16 s, with a room and a microphone"
    )

    def chain(self, about):
        return Chain(
            {
                "performer": build("performer/rules"),
                "voice": build("voice/additive"),
                "room": build("space/room"),
                "mic": build("space/mic"),
            },
            given=("notes",),
        )

    def unmix(self, parts, mix, abouts, steps=600):
        """Fit every player, their level and pitch curves and one shared room to the mixture alone."""
        chains = {}
        for name, s in parts.items():
            chains[name] = Chain(
                {
                    "performer": build("performer/rules"),
                    "curves": build("performer/curves", frames=s.frames),
                    "voice": build("voice/additive"),
                },
                given=("notes",),
            )
        master = Chain({"room": build("space/room"), "mic": build("space/mic")}, given=("audio",))
        whole = Ensemble(chains, master).to(mix.device)
        fit(whole, parts, mix, ("performance", "player", "recording"), steps=steps, lr=2e-2)
        with torch.no_grad():
            stems = whole(parts).extra["stems"]
            return {k: whole.master(Signal(audio=x)).audio for k, x in stems.items()}


@register("recipe", "bank")
class BankRecipe(Fitted):
    about = (
        "The fitted Iowa bank, one tilt and breath setting per player, with a room and a microphone"
    )

    def chain(self, about):
        return Chain(
            {
                "performer": build("performer/rules"),
                "voice": build("voice/bank", instrument=about["instrument"]),
                "room": build("space/room"),
                "mic": build("space/mic"),
            },
            given=("notes",),
        )


@register("recipe", "bank-raw")
class BankRaw(BankRecipe):
    about = "The fitted Iowa bank exactly as it is, dry, with no adaptation"
    steps = 0

    def chain(self, about):
        return Chain(
            {
                "performer": build("performer/rules"),
                "voice": build("voice/bank", instrument=about["instrument"]),
            },
            given=("notes",),
        )
