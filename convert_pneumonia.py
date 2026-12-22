"""Rebuild the Kaggle pneumonia model with the app's TensorFlow version.

Usage: python convert_pneumonia.py kaggle_pneumonia/pneumonia_weights.npz
"""
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


def build_model():
    base = tf.keras.applications.ResNet50(include_top=False, weights=None, input_shape=(224, 224, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.5)(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(base.input, output)


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python convert_pneumonia.py <pneumonia_weights.npz>")
    data = np.load(sys.argv[1])
    model = build_model()
    layers = [l for l in model.layers if l.get_weights()]
    counts = data["counts"]
    if len(layers) != len(counts):
        sys.exit(f"STOP: layer count differs ({len(layers)} here, {len(counts)} in file). Nothing saved.")

    for i, (layer, count) in enumerate(zip(layers, counts)):
        values = [data[f"w_{i}_{j}"] for j in range(int(count))]
        expected = [w.shape for w in layer.get_weights()]
        if [v.shape for v in values] != expected:
            sys.exit(f"STOP: shapes differ at layer {layer.name}. Nothing saved.")
        layer.set_weights(values)

    predicted = model.predict(data["check_x"], verbose=0)
    difference = float(np.max(np.abs(predicted - data["check_y"])))
    print("Largest prediction difference:", difference)
    if not difference <= 1e-3:
        sys.exit("STOP: predictions do not match Kaggle. Nothing saved.")

    target = Path(__file__).resolve().parent / "models" / "pneumonia_resnet50.keras"
    target.parent.mkdir(exist_ok=True)
    model.save(target)
    print("Saved", target)


if __name__ == "__main__":
    main()
