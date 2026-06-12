import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE    = 48
NUM_CLASSES = 7
BATCH_SIZE  = 64

# Alphabetical order — matches how flow_from_directory assigns class indices
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# Images per class in the train split (used to compute class weights)
_TRAIN_COUNTS = {
    0: 3995,   # angry
    1: 436,    # disgust  ← heavily under-represented
    2: 4097,   # fear
    3: 7215,   # happy
    4: 4965,   # neutral
    5: 4830,   # sad
    6: 3171,   # surprise
}


def compute_class_weights() -> dict:
    total = sum(_TRAIN_COUNTS.values())
    return {
        cls: total / (NUM_CLASSES * count)
        for cls, count in _TRAIN_COUNTS.items()
    }


def get_generators(
    train_dir: str,
    test_dir:  str,
    batch_size: int = BATCH_SIZE,
    validation_split: float = 0.10,
):
    """
    Build Keras generators from the image folder structure.

    train_dir / test_dir should each contain one sub-folder per emotion class.
    Returns (train_gen, val_gen, test_gen).
    """
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=12,
        width_shift_range=0.10,
        height_shift_range=0.10,
        horizontal_flip=True,
        zoom_range=0.10,
        shear_range=0.10,
        fill_mode="nearest",
        validation_split=validation_split,
    )
    test_aug = ImageDataGenerator(rescale=1.0 / 255)

    common = dict(
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
    )

    train_gen = train_aug.flow_from_directory(
        train_dir, subset="training", shuffle=True, **common
    )
    val_gen = train_aug.flow_from_directory(
        train_dir, subset="validation", shuffle=False, **common
    )
    test_gen = test_aug.flow_from_directory(
        test_dir, shuffle=False, **common
    )

    print(f"[INFO] Classes : {train_gen.class_indices}")
    print(
        f"[INFO] Samples  train={train_gen.samples} "
        f"val={val_gen.samples} test={test_gen.samples}"
    )

    return train_gen, val_gen, test_gen
