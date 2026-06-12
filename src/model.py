from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Conv2D, BatchNormalization, Activation, MaxPooling2D,
    Dropout, Flatten, Dense, Add, GlobalAveragePooling2D,
)

IMG_SIZE   = 48
NUM_CLASSES = 7


def _conv_bn_relu(x, filters: int, kernel: int = 3):
    x = Conv2D(filters, kernel, padding="same", kernel_initializer="he_normal")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x


def _residual_block(x, filters: int):
    """Mini residual block: two conv layers with a skip connection."""
    shortcut = Conv2D(filters, 1, padding="same", kernel_initializer="he_normal")(x)
    shortcut = BatchNormalization()(shortcut)

    x = _conv_bn_relu(x, filters)
    x = _conv_bn_relu(x, filters)

    x = Add()([x, shortcut])
    x = Activation("relu")(x)
    return x


def build_model() -> Model:
    """
    CNN with residual blocks for FER-2013 (48×48 grayscale → 7 classes).

    Architecture:
        Entry stem  → 3 residual stages (32/64/128 filters)
        → Global avg-pool → Dense head → softmax
    Approximate parameters: ~1.3 M
    """
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="face_input")

    # Entry stem
    x = _conv_bn_relu(inputs, 32, kernel=3)
    x = _conv_bn_relu(x,      32, kernel=3)
    x = MaxPooling2D(2)(x)
    x = Dropout(0.25)(x)

    # Stage 1 — 64 filters
    x = _residual_block(x, 64)
    x = MaxPooling2D(2)(x)
    x = Dropout(0.25)(x)

    # Stage 2 — 128 filters
    x = _residual_block(x, 128)
    x = MaxPooling2D(2)(x)
    x = Dropout(0.25)(x)

    # Stage 3 — 256 filters
    x = _residual_block(x, 256)
    x = MaxPooling2D(2)(x)
    x = Dropout(0.25)(x)

    # Head
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, kernel_initializer="he_normal")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Dropout(0.5)(x)

    outputs = Dense(NUM_CLASSES, activation="softmax", name="emotion_probs")(x)

    return Model(inputs, outputs, name="EmotionCNN")
