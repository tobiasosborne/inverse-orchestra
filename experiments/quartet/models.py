"""Small discriminative models on anonymous audio features and candidate clocks."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .clock import features
from .events import assemble, estimate, staff_features


@dataclass
class Ranker:
    scale: StandardScaler
    linear: LogisticRegression
    regression: HistGradientBoostingRegressor
    classifier: HistGradientBoostingClassifier
    forest: ExtraTreesClassifier

    def scores(self, x):
        a = self.regression.predict(x)
        b = self.classifier.predict_proba(x)[:, 1]
        c = self.linear.predict_proba(self.scale.transform(x))[:, 1]
        d = self.forest.predict_proba(x)[:, 1]
        return np.log(np.maximum(0.005, np.stack([a, b, c, d], axis=1))) @ np.array(
            [1.0, 1.0, 0.5, 1.0]
        )


def fit_ranker(x, y):
    # Positive grids are rare. Prefer good alignment within the right meter.
    w = np.where(y > 0, 15 * y**2, 1)
    scale = StandardScaler().fit(x)
    linear = LogisticRegression(max_iter=1500, alpha=33.0).fit(
        scale.transform(x), y > 0.44, sample_weight=w
    )
    reg = HistGradientBoostingRegressor(
        max_iter=110,
        l2_regularization=1,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        random_state=86,
        early_stopping=False,
    )
    clf = HistGradientBoostingClassifier(
        max_iter=90,
        l2_regularization=2,
        max_leaf_nodes=10,
        min_samples_leaf=20,
        random_state=86,
        early_stopping=False,
    )
    rf = ExtraTreesClassifier(n_estimators=90, min_samples_leaf=3, random_state=23, n_jobs=6)
    rf.fit(x, y > 0.4, sample_weight=w)
    rf.n_jobs = 1
    return Ranker(
        scale, linear, reg.fit(x, y, sample_weight=w), clf.fit(x, y > 0, sample_weight=w), rf
    )


@dataclass
class Decoder:
    ranker: Ranker
    staff: ExtraTreesClassifier

    def rank(self, d):
        options, values = features(d)
        scores = self.ranker.scores(values)
        indices = np.argsort(-scores)
        return [(options[i], float(scores[i])) for i in indices]

    def predict(self, d):
        ranking = self.rank(d)
        path = ranking[0][0]
        posterior = self.staff.predict_proba(staff_features(d))
        parts, _, triplets = estimate(d, path, posterior)
        score, ledger = assemble(path, parts, triplets)
        return score, ledger, ranking
