import json
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay

def compute_binary_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """
    Compute accuracy, precision, recall, f1 for binary classification.
    logits: shape (N, 2) or probabilities
    labels: shape (N,)
    """
    if logits.ndim == 1:
        # already probabilities for class 1
        preds = (logits >= 0.5).astype(int)
    else:
        preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }

def save_confusion_matrix(logits: np.ndarray, labels: np.ndarray, out_png: str, title: str = "Confusion Matrix") -> None:
    if logits.ndim == 1:
        preds = (logits >= 0.5).astype(int)
    else:
        preds = np.argmax(logits, axis=-1)
    cm = confusion_matrix(labels, preds, labels=[0,1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0,1])
    fig, ax = plt.subplots(figsize=(4,4))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

def dump_metrics(metrics: Dict[str, Any], path: str) -> None:
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
