"""Train the chest X-ray ResNet50 on a GPU. This file is not run by the web app.

NIH ChestX-ray14 is split by patient, 70/15/15. Kaggle pneumonia is pediatric and
is added to the training split only. No metric file is written until a run finishes.
"""

from __future__ import annotations

import numpy as np

from app.imaging.cxr import CXR_CLASSES, GRAD_CAM_LAYER, build_cxr_model, model_input_from_gray
from app.imaging.preprocess import clean_image
from training.cohort import (
    TEST_FRACTION,
    TRAIN_FRACTION,
    VAL_FRACTION,
    add_kaggle_training_only,
    rows_from_kaggle_tree,
    rows_from_nih_csv,
    split_nih,
    cap_no_finding,
    class_weights,
)

EPOCHS = 30
BATCH_SIZE = 32
HEAD_LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-5
CONV_BLOCK = "conv5"
# About five degrees. RandomRotation's factor is a fraction of a full circle.
ROTATION_FRACTION = 5 / 360


def training_augmentation():
    """Mild geometry and intensity changes. Horizontal flips are omitted on purpose."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(ROTATION_FRACTION),
            tf.keras.layers.RandomZoom(0.05),
            tf.keras.layers.RandomContrast(0.1),
        ]
    )


def compile_for(model, learning_rate: float):
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def fit_stage(model, train_data, val_data):
    import tensorflow as tf

    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )
    return model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[stop],
    )


def freeze_backbone(model):
    head_start = next(i for i, layer in enumerate(model.layers) if layer.__class__.__name__ == "GlobalAveragePooling2D")
    for index, layer in enumerate(model.layers):
        layer.trainable = index >= head_start


def unfreeze_top_block(model):
    for layer in model.layers:
        if layer.__class__.__name__ == "BatchNormalization":
            layer.trainable = False
        elif layer.name.startswith("conv5_"):
            layer.trainable = True
        elif layer.__class__.__name__ != "GlobalAveragePooling2D" and layer.name not in {"dense", "dropout", "dense_1"}:
            layer.trainable = False


def checkpoint_callback(tf, checkpoint_dir: Path, stage: str):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"{stage}.keras"
    return tf.keras.callbacks.ModelCheckpoint(str(path), save_weights_only=False, save_freq="epoch")


def stage_resume(checkpoint_dir: Path) -> tuple[str, int, Path | None]:
    state_path = checkpoint_dir / "resume.json"
    if not state_path.is_file():
        return "head", 0, None
    import json
    state = json.loads(state_path.read_text(encoding="utf-8"))
    stage = state["stage"]
    epoch = int(state["epoch"])
    path = checkpoint_dir / f"{stage}.keras"
    if stage == "head" and epoch >= EPOCHS:
        return "fine_tune", 0, checkpoint_dir / "head.keras"
    if stage == "fine_tune" and epoch >= EPOCHS:
        return "done", epoch, path
    return stage, epoch, path


def run_training_stages(model, train_data, val_data, checkpoint_dir: Path, resume: bool = False):
    """Run one head stage then one fine-tune stage, resuming from stage/epoch metadata."""
    import json
    import tensorflow as tf

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stage, start_epoch, checkpoint = stage_resume(checkpoint_dir) if resume else ("head", 0, None)
    if checkpoint is not None:
        model = tf.keras.models.load_model(checkpoint)
    histories = []
    stages = [("head", freeze_backbone, HEAD_LEARNING_RATE), ("fine_tune", unfreeze_top_block, FINE_TUNE_LEARNING_RATE)]
    stage_order = {"head": 0, "fine_tune": 1, "done": 2}
    for stage_index, (name, configure, rate) in enumerate(stages):
        if stage_index < stage_order.get(stage, 0):
            continue
        configure(model)
        compile_for(model, rate)
        initial = start_epoch if name == stage else 0
        for epoch in range(initial, EPOCHS):
            history = model.fit(train_data, validation_data=val_data, initial_epoch=epoch, epochs=epoch + 1,
                                callbacks=[tf.keras.callbacks.ModelCheckpoint(str(checkpoint_dir / f"{name}.keras"), save_weights_only=False)])
            model.save(checkpoint_dir / f"{name}.keras")
            (checkpoint_dir / "resume.json").write_text(json.dumps({"stage": name, "epoch": epoch + 1}), encoding="utf-8")
            histories.append(history)
        start_epoch = 0
    (checkpoint_dir / "resume.json").write_text(json.dumps({"stage": "done", "epoch": EPOCHS}), encoding="utf-8")
    return model, histories


def example_from_gray(gray: np.ndarray, training: bool, augment=None) -> np.ndarray:
    """Same clean_image and ResNet50 preprocessing used at inference, plus train-only augmentation."""
    cleaned = clean_image(gray)
    if training and augment is not None:
        import tensorflow as tf

        rgb = np.stack([cleaned, cleaned, cleaned], axis=-1).astype(np.float32)
        changed = np.asarray(augment(tf.constant(rgb[None, ...]), training=True))[0]
        cleaned = np.clip(changed[..., 0], 0, 255).astype(np.uint8)
    return model_input_from_gray(cleaned)


def main(argv=None):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Train the chest X-ray model on a T4 GPU.")
    parser.add_argument("--nih-csv", required=True)
    parser.add_argument("--nih-dir", required=True)
    parser.add_argument("--kaggle", required=True)
    parser.add_argument("--out", default="models/resnet50_cxr.keras")
    parser.add_argument("--metrics", default="metrics.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    _train(args)


def _train(args):
    import tensorflow as tf
    from pathlib import Path
    from PIL import Image

    from app.imaging.calibration import (
        apply_temperature,
        fit_temperature,
        reliability_bins,
        save_calibration,
    )
    from training.metrics import write_metrics

    nih = rows_from_nih_csv(Path(args.nih_csv))
    image_dir = Path(args.nih_dir)
    for row in nih:
        row["image"] = str(image_dir / row["image"])
    parts = add_kaggle_training_only(split_nih(nih), rows_from_kaggle_tree(Path(args.kaggle)))
    parts["train"] = cap_no_finding(parts["train"], maximum_ratio=1.0)
    weights = class_weights(parts["train"], CXR_CLASSES)
    augment = training_augmentation()

    def make_dataset(rows, training: bool):
        def generate():
            for row in rows:
                gray = np.asarray(Image.open(row["image"]).convert("L"), dtype=np.uint8)
                yield example_from_gray(gray, training, augment), CXR_CLASSES.index(row["label"])

        return tf.data.Dataset.from_generator(
            generate,
            output_signature=(
                tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32),
                tf.TensorSpec(shape=(), dtype=tf.int32),
            ),
        ).batch(BATCH_SIZE)

    checkpoint_dir = Path(args.out).parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model = build_cxr_model()
    train_data = make_dataset(parts["train"], True)
    val_data = make_dataset(parts["val"], False)
    model, _histories = run_training_stages(model, train_data, val_data, checkpoint_dir, resume=args.resume)
    truths = []
    probabilities = []
    for row in parts["test"]:
        gray = np.asarray(Image.open(row["image"]).convert("L"), dtype=np.uint8)
        batch = example_from_gray(gray, training=False)[None, ...]
        probabilities.append(np.asarray(model.predict(batch, verbose=0)[0]))
        truths.append(CXR_CLASSES.index(row["label"]))
    if truths:
        write_metrics(Path(args.metrics), truths, np.stack(probabilities))
    val_truths = []
    val_probabilities = []
    for row in parts["val"]:
        gray = np.asarray(Image.open(row["image"]).convert("L"), dtype=np.uint8)
        batch = example_from_gray(gray, training=False)[None, ...]
        val_probabilities.append(np.asarray(model.predict(batch, verbose=0)[0]))
        val_truths.append(CXR_CLASSES.index(row["label"]))
    if val_truths:
        temperature = fit_temperature(np.stack(val_probabilities), val_truths)
        bins = []
        if truths:
            scaled = np.vstack([apply_temperature(row, temperature) for row in probabilities])
            bins = reliability_bins(
                scaled.max(axis=1),
                scaled.argmax(axis=1) == np.asarray(truths),
            )
        save_calibration(Path(args.out).with_name("cxr_calibration.json"), temperature, bins)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    return (
        f"Saved {args.out}. Patient split {TRAIN_FRACTION:.0%}/{VAL_FRACTION:.0%}/{TEST_FRACTION:.0%}. "
        f"Grad-CAM layer {GRAD_CAM_LAYER}."
    )


if __name__ == "__main__":
    main()
