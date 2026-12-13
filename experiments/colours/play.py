"""An event-level adapter for the existing concert-pitch and performance interfaces."""

from dataclasses import replace
from pathlib import Path

from experiments.library import Note, Player
from experiments.library.play import random_stream
from symphony.performance import AcousticBackend, VoiceResolution
from symphony.performance.synth import _synthesize_envelope, render_event_audio

from .modal import Drums, combine_roll, instrument, smooth_ends

PITCHED = ("Harp", "Harp bass", "Piccolo")


class Colours:
    def __init__(self, folder="runs/colours/bank", *, sample_rate=24000, a4_hz=440):
        root = Path(folder)
        self.sample_rate = sample_rate
        self.a4_hz = a4_hz
        self.backend = AcousticBackend(root / "pitched.npz", sample_rate=sample_rate, a4_hz=a4_hz)
        self.control = AcousticBackend(sample_rate=sample_rate, a4_hz=a4_hz)
        self.drums = Drums(root / "drums.npz", sample_rate=sample_rate, a4_hz=a4_hz)

    def tone(self, note: Note, player: Player, *, roll_hz=None, variant="full", previous=None):
        """One dry mono note, with the same roll spacing in the fallback control."""
        voice = instrument(note, player)
        if voice and variant != "fallback":
            return self.drums.tone(note, player, roll_hz=roll_hz, variant=variant)
        if variant not in ("full", "fallback"):
            raise ValueError("Percussion controls only apply to measured drums")
        if roll_hz is not None:
            if voice is None:
                raise ValueError("Expected a percussion voice for a roll")
            return combine_roll(
                note,
                player,
                roll_hz,
                self.sample_rate,
                lambda hit: self.tone(hit, player, variant=variant),
            )
        if variant == "fallback" and (voice or player.family in PITCHED):
            if voice and voice != "Timpani":
                player = replace(player, family="Percussion")
            env = self.backend.fallback.trajectory(note, player, previous=previous)
        else:
            env, _ = self.backend.trajectory(note, player, previous=previous)
        y = _synthesize_envelope(
            env,
            self.sample_rate,
            random_stream(note, player, "carrier"),
            random_stream(note, player, "noise"),
            noise_enabled=player.noise_scale > 0,
        )
        return smooth_ends(y, self.sample_rate)

    def event(self, event, player, config, *, roll_hz=None, fallback=False):
        """Use with a performance ScheduledEvent. Return sample index, dry audio and resolution."""
        if (self.sample_rate, self.a4_hz) != (config.sample_rate, config.a4_hz):
            raise ValueError("The performance and bank rates or tuning differ")
        control = player.to_library_player(
            detune_cents=player.detune_cents + event.detune_offset_cents,
            attack_scale=event.attack_scale,
            release_scale=event.release_scale,
        )
        note = Note(
            player.player_id,
            float(event.pitch),
            event.onset_s,
            event.duration_s,
            int(event.velocity),
            end_velocity=int(event.end_velocity),
        )
        voice = instrument(note, control)
        if voice is None:
            if roll_hz is not None:
                raise ValueError("No matching percussion voice")
            backend = self.control if fallback and player.family in PITCHED else self.backend
            return render_event_audio(event, player, backend, config)
        y = self.tone(note, control, roll_hz=roll_hz, variant="fallback" if fallback else "full")
        resolution = (
            VoiceResolution("fallback", "fallback/" + player.family, "control")
            if fallback
            else VoiceResolution("library", "modes/" + voice, None)
        )
        return (
            round(event.onset_s * self.sample_rate),
            y * event.gain_scale,
            resolution,
        )
