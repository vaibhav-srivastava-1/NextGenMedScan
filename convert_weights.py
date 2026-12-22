"""Rebuild the Kaggle-trained model with the app's own TensorFlow version.

Usage (from the project folder, with .venv active):
    python convert_weights.py path/to/cxr_weights.npz
"""
import sys
from pathlib import Path

import numpy as np

from app.imaging.cxr import MODEL_INPUT_SIZE, build_cxr_model


def weighted_layers(layer):
    for item in layer.layers:
        if getattr(item, "layers", None):
            yield from weighted_layers(item)
        elif any(w.dtype.kind == "f" for w in item.get_weights()):
            yield item


def main():
    source = Path(sys.argv[1])
    data = np.load(source)
    if data["check_x"].shape[1:3] != (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE):
        sys.exit(f"Expected {MODEL_INPUT_SIZE}x{MODEL_INPUT_SIZE} check input. Nothing saved.")
    model = build_cxr_model()
    layers = list(weighted_layers(model))
    if len(layers) != len(data["counts"]):
        sys.exit(f"Layer count differs: app {len(layers)}, Kaggle {len(data['counts'])}. Nothing saved.")
    for i, layer in enumerate(layers):
        values = [data[f"w_{i}_{j}"] for j in range(int(data["counts"][i]))]
        layer.set_weights(values)

    difference = float(np.max(np.abs(model.predict(data["check_x"], verbose=0) - data["check_y"])))
    print("Largest prediction difference:", difference)
    if difference > 0.01:
        sys.exit("Predictions do not match Kaggle. Nothing saved.")

    # Test-only weights never go into the app's models folder
    test_only = source.name.startswith("TEST_ONLY_")
    target = Path("instance/TEST_ONLY_resnet50_cxr.keras" if test_only else "models/resnet50_cxr.keras")
    target.parent.mkdir(exist_ok=True)
    model.save(target)
    print("Saved", target)


if __name__ == "__main__":
    main()
