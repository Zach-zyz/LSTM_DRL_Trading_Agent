"""Shared classification evaluation utility, reused by baselines now and the LSTM later."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


@dataclass
class ClassificationReport:
    confusion_matrix: list
    per_class_precision: dict
    per_class_recall: dict
    per_class_f1: dict
    macro_f1: float
    balanced_accuracy: float
    accuracy: float
    support: dict


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, label_map: dict) -> ClassificationReport:
    idx_to_name = {v: k for k, v in label_map.items()}
    labels_sorted = sorted(label_map.values())
    names_sorted = [idx_to_name[i] for i in labels_sorted]

    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_sorted, average=None, zero_division=0
    )
    macro_f1 = f1.mean()
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    accuracy = float((y_true == y_pred).mean())

    return ClassificationReport(
        confusion_matrix=cm.tolist(),
        per_class_precision={name: float(p) for name, p in zip(names_sorted, precision)},
        per_class_recall={name: float(r) for name, r in zip(names_sorted, recall)},
        per_class_f1={name: float(f) for name, f in zip(names_sorted, f1)},
        macro_f1=float(macro_f1),
        balanced_accuracy=float(balanced_acc),
        accuracy=accuracy,
        support={name: int(s) for name, s in zip(names_sorted, support)},
    )


def report_to_dict(report: ClassificationReport) -> dict:
    return asdict(report)


def print_report(report: ClassificationReport) -> None:
    print(f"Accuracy: {report.accuracy:.4f}  Balanced Accuracy: {report.balanced_accuracy:.4f}  Macro F1: {report.macro_f1:.4f}")
    print(f"{'class':<10}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for name in report.per_class_precision:
        print(f"{name:<10}{report.per_class_precision[name]:>10.4f}"
              f"{report.per_class_recall[name]:>10.4f}{report.per_class_f1[name]:>10.4f}"
              f"{report.support[name]:>10d}")
    print("Confusion matrix (rows=true, cols=pred):")
    for row in report.confusion_matrix:
        print(row)


def save_report(report: ClassificationReport, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(report_to_dict(report), f, indent=2)
