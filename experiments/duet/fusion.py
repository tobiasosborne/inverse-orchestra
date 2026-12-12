"""Two independent decisions at each pitch attack allow genuine shared notes."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)


@dataclass
class Player:
    trees: ExtraTreesClassifier
    boost: HistGradientBoostingClassifier
    delay: HistGradientBoostingRegressor
    duration: HistGradientBoostingRegressor

    @classmethod
    def fit(cls, x, observations):
        y = observations[:, 0] > 0
        forest = ExtraTreesClassifier(
            n_estimators=96, min_samples_leaf=3, max_depth=22, n_jobs=5, random_state=21
        )
        forest.fit(x, y)
        forest.n_jobs = 1
        config = {
            "max_iter": 115,
            "max_leaf_nodes": 16,
            "min_samples_leaf": 42,
            "l2_regularization": 1.5,
            "early_stopping": False,
            "random_state": 38,
        }
        model = HistGradientBoostingClassifier(**config).fit(x, y)
        delay = HistGradientBoostingRegressor(**config).fit(
            x[y], observations[y, 1].clip(-0.06, 0.06)
        )
        duration = HistGradientBoostingRegressor(**config).fit(
            x[y], np.log(observations[y, 2].clip(0.025, 6))
        )
        return cls(forest, model, delay, duration)

    def estimate(self, x):
        return np.column_stack(
            [
                self.boost.predict_proba(x)[:, 1],
                self.trees.predict_proba(x)[:, 1],
                self.delay.predict(x).clip(-0.05, 0.05),
                np.exp(self.duration.predict(x)).clip(0.025, 6),
            ]
        )


def decode(events, stats, thresholds=(0.48, 0.35), blend=0.60):
    output = []
    for k, values in enumerate(stats):
        prob = blend * values[:, 0] + (1 - blend) * values[:, 1]
        keep = prob >= thresholds[k]
        if k == 1:
            keep &= events[:, 2] >= 54
        starts = np.maximum(0, events[:, 0] + values[:, 2])
        for j in np.flatnonzero(keep):
            output.append([starts[j], starts[j] + values[j, 3], events[j, 2], k])
    return np.array(sorted(output)).reshape(-1, 4)
