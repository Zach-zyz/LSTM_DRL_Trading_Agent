"""Phase 2 baseline models, trained on row-level features from dataset.py."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from src.evaluate import evaluate_predictions


def majority_class_baseline(y_train: np.ndarray, n_eval: int) -> np.ndarray:
    values, counts = np.unique(y_train, return_counts=True)
    majority_class = values[np.argmax(counts)]
    return np.full(n_eval, majority_class)


def naive_momentum_baseline(prior_log_return: np.ndarray, label_map: dict, epsilon: float = 0.0) -> np.ndarray:
    """Predicts bullish if prior bar's log_return_1 > epsilon, bearish if < -epsilon, else neutral."""
    preds = np.full(len(prior_log_return), label_map["neutral"])
    preds[prior_log_return > epsilon] = label_map["bullish"]
    preds[prior_log_return < -epsilon] = label_map["bearish"]
    return preds


def train_logistic_regression(X_train, y_train, cfg) -> LogisticRegression:
    params = cfg.baselines["logistic_regression"]
    model = LogisticRegression(
        max_iter=params["max_iter"],
        class_weight=params["class_weight"],
        random_state=cfg.baselines["random_seed"],
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, cfg) -> RandomForestClassifier:
    params = cfg.baselines["random_forest"]
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        class_weight=params["class_weight"],
        random_state=cfg.baselines["random_seed"],
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_mlp(X_train, y_train, cfg) -> MLPClassifier:
    params = cfg.baselines["mlp"]
    model = MLPClassifier(
        hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
        max_iter=params["max_iter"],
        early_stopping=params["early_stopping"],
        random_state=cfg.baselines["random_seed"],
    )
    model.fit(X_train, y_train)
    return model


def run_all_baselines(dataset: dict, cfg, eval_split: str = "val") -> dict:
    X_train, y_train = dataset["X_train"], dataset["y_train"]
    X_eval, y_eval = dataset[f"X_{eval_split}"], dataset[f"y_{eval_split}"]
    label_map = cfg.labeling.label_map

    feature_columns = dataset["metadata"].feature_columns
    log_return_idx = feature_columns.index("log_return_1")
    prior_log_return_eval = X_eval[:, log_return_idx]

    results = {}

    y_pred_majority = majority_class_baseline(y_train, len(y_eval))
    results["majority_class"] = evaluate_predictions(y_eval, y_pred_majority, label_map)

    y_pred_momentum = naive_momentum_baseline(prior_log_return_eval, label_map)
    results["naive_momentum"] = evaluate_predictions(y_eval, y_pred_momentum, label_map)

    lr_model = train_logistic_regression(X_train, y_train, cfg)
    results["logistic_regression"] = evaluate_predictions(y_eval, lr_model.predict(X_eval), label_map)

    rf_model = train_random_forest(X_train, y_train, cfg)
    results["random_forest"] = evaluate_predictions(y_eval, rf_model.predict(X_eval), label_map)

    mlp_model = train_mlp(X_train, y_train, cfg)
    results["mlp"] = evaluate_predictions(y_eval, mlp_model.predict(X_eval), label_map)

    return results
