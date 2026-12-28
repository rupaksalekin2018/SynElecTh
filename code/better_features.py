"""More features for the gradient boosting model.

The features of train_ml.py compare a week with the usual week of the year.
These features also use:
- the seven separate days of the week,
- the weeks of the same season, but outside of the theft period,
- the week before and the week after.
"""

import numpy as np

from load_data import WEEKS
from train_ml import SMALL, make_features

SAME = 5e-4                    # kWh. Two readings are the same below this difference.
YEARS_IN_ONE_STEP = 2000       # it keeps the use of memory low


def describe_days(x):
    """Return 14 values for each week. The array x is (years, 52, 7, 24)."""
    mean = x.mean(axis=3)
    top = x.max(axis=3)
    week_mean = mean.mean(axis=2)
    spread = np.sort(x.std(axis=3) / (mean + SMALL), axis=2)    # from flat to uneven days
    change = np.abs(np.diff(x, axis=2)).max(axis=3)             # day to day
    at_top = (x >= top[..., None] - SAME) & (top[..., None] > 0.01)
    zero = (x == 0).mean(axis=2)
    values = [
        np.log(week_mean + SMALL),
        np.log(top.max(axis=2) + SMALL),                        # highest reading
        np.log(top.mean(axis=2) + SMALL),
        np.log(x.min(axis=3).mean(axis=2) + SMALL),             # base use
        np.log(mean.min(axis=2) + SMALL),                       # lowest day
        np.log(mean.max(axis=2) + SMALL),                       # highest day
        spread[:, :, 0], spread[:, :, 3], spread[:, :, 6],
        mean.std(axis=2) / (week_mean + SMALL),
        (change < SAME).mean(axis=2),                           # days that repeat
        at_top.sum(axis=3).mean(axis=2),                        # hours at the maximum
        zero.max(axis=2), zero.mean(axis=2),
    ]
    return np.stack(values, axis=2)


def similarity(a, b):
    """Return the correlation of two daily profiles."""
    a = a - a.mean(axis=2, keepdims=True)
    b = b - b.mean(axis=2, keepdims=True)
    size = np.sqrt((a * a).sum(axis=2) * (b * b).sum(axis=2))
    return (a * b).sum(axis=2) / (size + 1e-9)


def add_features(kwh):
    x = kwh.reshape(len(kwh), WEEKS, 7, 24)
    first = make_features(kwh).reshape(len(kwh), WEEKS, -1)
    values = describe_days(x)

    # Compare with all the weeks of the year.
    usual = np.median(values, axis=1, keepdims=True)
    variation = np.median(np.abs(values - usual), axis=1, keepdims=True) + 0.02

    # Compare with the weeks that are 5 to 8 weeks away. A theft has 30 days or less.
    # At the start and at the end of the year, use the weeks on the other side.
    weeks = np.pad(np.arange(WEEKS), 8, mode="reflect")
    near = [values[:, weeks[8 + move:8 + move + WEEKS]]
            for move in (-8, -7, -6, -5, 5, 6, 7, 8)]
    season = np.median(near, axis=0)

    # Compare the shape of the day with the usual shape, normal and reversed.
    profile = x.mean(axis=2)
    usual_profile = np.median(profile, axis=1, keepdims=True)
    same_shape = similarity(profile, usual_profile)
    reversed_shape = similarity(profile[:, :, ::-1], usual_profile)
    shapes = np.stack([same_shape, reversed_shape, reversed_shape - same_shape], axis=2)

    compared = np.concatenate(
        [(values - usual) / variation, values - season, shapes], axis=2)
    week = np.arange(WEEKS)
    before = compared[:, np.maximum(week - 1, 0)]
    after = compared[:, np.minimum(week + 1, WEEKS - 1)]
    features = np.concatenate([first, values, compared, before, after], axis=2)
    return features.reshape(len(kwh) * WEEKS, -1).astype(np.float32)


def make_better_features(kwh):
    parts = [add_features(kwh[start:start + YEARS_IN_ONE_STEP])
             for start in range(0, len(kwh), YEARS_IN_ONE_STEP)]
    return np.concatenate(parts)
