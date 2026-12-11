"""Baseline CNN for EuroSAT (Phase 2)."""

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from keras import layers

INPUT_SHAPE = (64, 64, 3) 
NUM_CLASSES = 10


def build_baseline_cnn():
    inputs = keras.Input(shape=INPUT_SHAPE)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D(2)(x)          # ۶۴×۶۴ -> ۳۲×۳۲

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)          # ۳۲×۳۲ -> ۱۶×۱۶

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)          # ۱۶×۱۶ -> ۸×۸

    # تبدیل نقشه‌ی ویژگی‌ها به یه بردار (۸×۸×۱۲۸ = ۸۱۹۲)
    x = layers.Flatten()(x)

    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)   # احتمال هر ۱۰ کلاس

    return keras.Model(inputs, outputs, name="baseline_cnn")


def compile_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",   # لیبل‌ها عدد صحیح ۰ تا ۹ هستن
        metrics=["accuracy"],                     # دقت رو خودش حساب می‌کنه
    )
    return model
