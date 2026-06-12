import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from .preprocess import EMOTION_LABELS, NUM_CLASSES

CM_PATH = "models/confusion_matrix.png"


def evaluate_model(model, test_gen) -> None:
    """Print accuracy, classification report, and save confusion-matrix plots."""
    # Reset generator to start from the beginning
    test_gen.reset()

    loss, acc = model.evaluate(test_gen, verbose=1)
    print(f"\n{'='*52}")
    print(f"  Test Accuracy : {acc * 100:.2f}%")
    print(f"  Test Loss     : {loss:.4f}")
    print(f"{'='*52}\n")

    # Predict all batches
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes

    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=EMOTION_LABELS, digits=4))

    _plot_confusion_matrix(y_true, y_pred)


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_norm],
        ["d", ".2f"],
        ["Counts", "Normalised"],
    ):
        sns.heatmap(
            data,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=EMOTION_LABELS,
            yticklabels=EMOTION_LABELS,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix ({title})", fontsize=13)
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=120)
    plt.close(fig)
    print(f"[INFO] Confusion matrix → {CM_PATH}")
