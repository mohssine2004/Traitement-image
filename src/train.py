import os

import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.optimizers import Adam

from .model import build_model
from .preprocess import compute_class_weights, get_generators

BATCH_SIZE    = 64
EPOCHS        = 100
LEARNING_RATE = 1e-3
MODEL_PATH    = os.path.join("models", "emotion_model.h5")
HISTORY_PLOT  = os.path.join("models", "training_history.png")

TRAIN_DIR = os.path.join("data", "archive", "train")
TEST_DIR  = os.path.join("data", "archive", "test")


def train(train_dir: str = TRAIN_DIR, test_dir: str = TEST_DIR):
    """Train the CNN and return (model, history, test_gen)."""
    train_gen, val_gen, test_gen = get_generators(train_dir, test_dir, BATCH_SIZE)
    class_weights = compute_class_weights()

    print("\n[INFO] Class weights (to handle imbalance):")
    from .preprocess import EMOTION_LABELS
    for idx, w in class_weights.items():
        print(f"  {EMOTION_LABELS[idx]:>10s} [{idx}] → {w:.3f}")

    model = build_model()
    model.summary()

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs",   exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    print(f"\n[INFO] Training up to {EPOCHS} epochs (batch={BATCH_SIZE}) ...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    _plot_history(history)
    print(f"[INFO] Best model saved → {MODEL_PATH}")
    return model, history, test_gen


def _plot_history(history) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (tr, vl), title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
    ):
        ax.plot(history.history[tr], label="Train")
        ax.plot(history.history[vl], label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(HISTORY_PLOT, dpi=120)
    plt.close(fig)
    print(f"[INFO] Training curves → {HISTORY_PLOT}")
