"""Cross only the learned settings. Reuse an identical score and random seed."""

from dataclasses import replace

from .model import Ensemble, Gesture, Hall, Profile, Recorder, average


def controls(own, other, studio):
    return {
        "neutral": Profile(),
        "shared": average(own, other),
        "opposite": other,
        "recorder": Profile(recorder=own.recorder),
        "studio": replace(own, ensemble=Ensemble()),
        "refit_studio": studio,
        "players": Profile(ensemble=own.ensemble),
        "other_players": replace(own, ensemble=other.ensemble),
        "other_studio": replace(other, ensemble=own.ensemble),
        "no_hall": replace(own, hall=Hall(late=0.0)),
        "neutral_hall": replace(own, hall=Hall()),
        "no_eq": replace(own, recorder=Recorder(side=own.recorder.side)),
        "no_balance": replace(own, ensemble=Ensemble(gesture=own.ensemble.gesture)),
        "no_gesture": replace(own, ensemble=replace(own.ensemble, gesture=Gesture())),
        "full": own,
    }
