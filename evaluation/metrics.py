from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)
from typing import Dict, Tuple, List, Any
import logging

logger = logging.getLogger(__name__)


def evaluate(y_true: List[str], y_pred: List[str], labels: List[str] = None) -> Dict[str, Any]:
    """Evaluate classification performance with comprehensive metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        labels: List of label names for better reporting

    Returns:
        Dict containing various performance metrics

    Raises:
        ValueError: If inputs are invalid
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have same length")

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty predictions")

    if not all(isinstance(label, str) for label in y_true + y_pred):
        raise ValueError("All labels must be strings")

    try:
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)

        # Use weighted averages for multi-class
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        # Classification report
        report = classification_report(y_true, y_pred, labels=labels, zero_division=0)

        metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "precision_per_class": precision_per_class.tolist(),
            "recall_per_class": recall_per_class.tolist(),
            "f1_per_class": f1_per_class.tolist(),
            "confusion_matrix": cm.tolist(),
            "report": report,
            "num_samples": len(y_true),
            "num_classes": len(set(y_true))
        }

        logger.info(f"Evaluation completed: Accuracy={accuracy:.3f}, F1={f1:.3f}")
        print("=" * 50)
        print("CLASSIFICATION REPORT")
        print("=" * 50)
        print(metrics["report"])
        print(".3f")
        print(".3f")
        print(".3f")
        print(f"Number of samples: {metrics['num_samples']}")
        print(f"Number of classes: {metrics['num_classes']}")

        return metrics

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise RuntimeError(f"Failed to evaluate predictions: {e}")


def evaluate_with_thresholds(y_true: List[str], y_scores: List[float],
                           thresholds: List[float] = [0.5, 0.7, 0.9]) -> Dict[str, Any]:
    """Evaluate performance at different confidence thresholds.

    Args:
        y_true: Ground truth labels
        y_scores: Prediction confidence scores
        thresholds: Confidence thresholds to evaluate at

    Returns:
        Dict with metrics at each threshold
    """
    if len(y_true) != len(y_scores):
        raise ValueError("y_true and y_scores must have same length")

    results = {}
    for threshold in thresholds:
        # Convert scores to binary predictions based on threshold
        y_pred_threshold = ["HIGH" if score >= threshold else "LOW"
                          for score in y_scores]

        y_true_binary = ["HIGH"] * len(y_true)  # Assuming all true labels are "correct"

        try:
            accuracy = accuracy_score(y_true_binary, y_pred_threshold)
            precision = precision_score(y_true_binary, y_pred_threshold,
                                      average='binary', pos_label='HIGH', zero_division=0)
            results[f"threshold_{threshold}"] = {
                "accuracy": float(accuracy),
                "precision": float(precision)
            }
        except Exception as e:
            logger.warning(f"Failed to evaluate at threshold {threshold}: {e}")
            results[f"threshold_{threshold}"] = {"error": str(e)}

    return results