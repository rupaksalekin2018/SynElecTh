"""Compare methods for the class imbalance on the reference variant.

The script tries each method with some settings. The validation split selects
the setting and the threshold. Then the script trains the selected models with
three random seeds and uses the test split. The methods change only the training
data. The validation and test splits stay as they are.
This script is not a part of run.py, because it takes some hours.
Example:  python compare_methods.py fluvius
"""

import argparse

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from balance import smote, undersample, week_weights
from better_features import make_better_features
from load_data import WEEKS, load_split
from results import best_threshold
from settings import (EPOCHS, FOLDERS, REFERENCE, SEED, SPLITS, TRAIN_METERS,
                      dataset_folder, variant_folder)
from train_dl import find_device, predict, scale, train_network
from train_ml import make_features

SEEDS = (SEED, SEED + 1, SEED + 2)
TREE_SETTINGS = {
    "none": [0],
    "SMOTE": [0.01, 0.03, 0.1, 0.3, 1],        # theft weeks for one normal week
    "undersampling": [100, 50, 20, 10, 5, 1],  # normal weeks for one theft week
    "class weight": [3, 10, 30, 100, 300],     # weight of a theft week
}
NETWORK_SETTINGS = {
    "none": [0],
    "class weight": [3, 10, 100],              # weight of a theft week
    "oversampling": [3, 10],                   # copies of each year with theft
}


def train_trees(data, method, setting, seed):
    """Train gradient boosting. Return the scores of validation and test."""
    features, theft = data["train"]
    rng = np.random.default_rng(seed)
    weights = None
    if method == "SMOTE":
        features, theft = smote(features, theft, setting, rng)
    elif method == "undersampling":
        features, theft = undersample(features, theft, setting, rng)
    elif method == "class weight":
        weights = week_weights(theft, setting)
    model = HistGradientBoostingClassifier(     # same model as in train_ml.py
        max_iter=300, learning_rate=0.05, l2_regularization=1.0,
        early_stopping=False, random_state=seed)
    model.fit(features, theft, sample_weight=weights)
    return {split: model.predict_proba(data[split][0])[:, 1]
            for split in ("validation", "test")}


def train_images(data, method, setting, seed):
    """Train the network of train_dl.py. Return the scores of validation and test."""
    x, classes, epochs = data
    device = find_device()
    model = train_network(
        x, classes, epochs, device, seed,
        weight=setting if method == "class weight" else 1,
        copies=setting if method == "oversampling" else 1)
    return {split: predict(model, x[split], device).reshape(-1)
            for split in ("validation", "test")}


def measure(theft, score, threshold):
    found = score >= threshold
    return {
        "ROC AUC": roc_auc_score(theft, score),
        "average precision": average_precision_score(theft, score),
        "F1": f1_score(theft, found),
        "precision": precision_score(theft, found, zero_division=0),
        "recall": recall_score(theft, found),
    }


def measure_weeks(classes, scores):
    """Test results when one example is one week."""
    theft = {split: classes[split].reshape(-1) > 0 for split in scores}
    threshold = best_threshold(theft["validation"], scores["validation"])
    values = measure(theft["test"], scores["test"], threshold)
    for theft_class in range(1, 13):
        rows = classes["test"].reshape(-1) == theft_class
        values[f"recall of class {theft_class}"] = (
            (scores["test"][rows] >= threshold).mean() if rows.any() else None)
    return values


def measure_years(classes, scores):
    """Test results when one example is one year of a home.

    The score of a year is the highest score of its 52 weeks. This is a
    different task. Do not compare its results with the results for weeks.
    """
    theft = {split: (classes[split] > 0).any(axis=1) for split in scores}
    highest = {split: scores[split].reshape(-1, WEEKS).max(axis=1) for split in scores}
    threshold = best_threshold(theft["validation"], highest["validation"])
    return measure(theft["test"], highest["test"], threshold)


def compare(model, train, data, settings, classes, tables):
    """Select the setting of each method, then get the test results."""
    theft = classes["validation"].reshape(-1) > 0
    for method, choices in settings.items():
        tried = {}
        for setting in choices:
            scores = train(data, method, setting, SEED)
            value = average_precision_score(theft, scores["validation"])
            tried[setting] = value, scores
            tables["settings"].append({
                "model": model, "method": method, "setting": float(setting),
                "validation_average_precision": round(value, 3)})
            print(model, method, setting, round(value, 3), flush=True)
        best = max(tried, key=lambda setting: tried[setting][0])
        for seed in SEEDS:
            scores = tried[best][1] if seed == SEED else train(data, method, best, seed)
            for unit, function in (("weeks", measure_weeks), ("years", measure_years)):
                tables[unit].append({"model": model, "method": method,
                                     "setting": float(best), "seed": seed,
                                     **function(classes, scores)})


def summarize(rows):
    """Return the mean and the standard deviation of the three seeds."""
    table = pl.DataFrame(rows, infer_schema_length=None)
    measures = table.columns[4:]
    main_measures = [name for name in measures if not name.startswith("recall of")]
    table = table.group_by("model", "method", "setting", maintain_order=True).agg(
        [pl.col(name).mean() for name in measures]
        + [pl.col(name).std().alias(f"{name} deviation") for name in main_measures])
    return table.with_columns(pl.col(pl.Float64).round(3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=FOLDERS)
    name = parser.parse_args().name
    folder = variant_folder(name, *REFERENCE)
    output = dataset_folder(name) / "baseline_results"

    kwh, classes = {}, {}
    for split in SPLITS:
        kwh[split], classes[split] = load_split(folder, split, TRAIN_METERS[name])
    tables = {"settings": [], "weeks": [], "years": []}

    for model, function in (("gradient boosting", make_features),
                            ("gradient boosting with more features", make_better_features)):
        data = {split: (function(kwh[split]), classes[split].reshape(-1) > 0)
                for split in SPLITS}
        compare(model, train_trees, data, TREE_SETTINGS, classes, tables)
    del data

    images = {split: scale(kwh.pop(split)) for split in SPLITS}
    compare("convolutional network", train_images, (images, classes, EPOCHS[name]),
            NETWORK_SETTINGS, classes, tables)

    pl.DataFrame(tables["settings"]).write_csv(output / "imbalance_settings.csv")
    summarize(tables["weeks"]).write_csv(output / "imbalance_weeks.csv")
    summarize(tables["years"]).write_csv(output / "imbalance_years.csv")


if __name__ == "__main__":
    main()
