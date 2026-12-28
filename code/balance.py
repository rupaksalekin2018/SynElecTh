"""Methods for the class imbalance. They change the training data only.

Very few weeks have theft (0.3% to 0.4%). Thus, a model sees many normal weeks
and few theft weeks.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

NEIGHBOURS = 5                 # as in the first SMOTE paper (Chawla et al., 2002)


def smote(features, theft, share, rng):
    """Make new theft weeks between two theft weeks that are near.

    share: number of theft weeks divided by the number of normal weeks,
    after this step. A share of 1 gives two classes of the same size.
    """
    old = features[theft]
    number = int(share * (~theft).sum()) - len(old)
    if number <= 0:
        return features, theft
    # Divide by the standard deviation. Then each feature has the same importance.
    scaled = old / (features.std(axis=0) + 1e-9)
    search = NearestNeighbors(n_neighbors=NEIGHBOURS + 1).fit(scaled)
    near = search.kneighbors(scaled, return_distance=False)[:, 1:]
    first = rng.integers(len(old), size=number)
    second = near[first, rng.integers(NEIGHBOURS, size=number)]
    position = rng.random((number, 1), dtype=np.float32)
    new = old[first] + position * (old[second] - old[first])
    return (np.concatenate([features, new]),
            np.concatenate([theft, np.ones(number, dtype=bool)]))


def undersample(features, theft, normal_weeks, rng):
    """Keep all theft weeks and some normal weeks (normal_weeks for one theft week)."""
    normal = np.flatnonzero(~theft)
    number = min(int(normal_weeks * theft.sum()), len(normal))
    keep = np.sort(np.concatenate([
        np.flatnonzero(theft), rng.choice(normal, number, replace=False)]))
    return features[keep], theft[keep]


def week_weights(theft, weight):
    """Give a theft week more importance than a normal week."""
    return np.where(theft, float(weight), 1.0)
