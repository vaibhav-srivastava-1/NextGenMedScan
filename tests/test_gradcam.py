import numpy as np
import pytest

from app.imaging.cxr import GRAD_CAM_LAYER, grad_cam_overlay

tf = pytest.importorskip("tensorflow")


def _model(weight, bias):
    inputs = tf.keras.Input((224, 224, 3))
    pooled = tf.keras.layers.AveragePooling2D(32)(inputs)
    conv = tf.keras.layers.Conv2D(1, 1, use_bias=False, name=GRAD_CAM_LAYER,
                                  kernel_initializer=tf.keras.initializers.Constant(0.01))(pooled)
    features = tf.keras.layers.GlobalAveragePooling2D()(conv)
    outputs = tf.keras.layers.Dense(2, activation="softmax",
                                    kernel_initializer=tf.keras.initializers.Constant(weight),
                                    bias_initializer=tf.keras.initializers.Constant(bias))(features)
    return tf.keras.Model(inputs, outputs)


def _image():
    gray = np.zeros((512, 512), dtype=np.uint8)
    gray[:256, :256] = 255
    return gray


def test_saturated_prediction_still_has_a_heatmap():
    model = _model(np.array([[1.0, 0.0]]), np.array([200.0, 0.0]))
    overlay = grad_cam_overlay(model, _image())
    assert model.predict(np.zeros((1, 224, 224, 3)), verbose=0)[0, 0] == 1.0
    assert overlay is not None
    # hot (red) where the evidence is, cold (blue) elsewhere
    assert overlay[50, 50, 0] > overlay[50, 50, 2]
    assert overlay[450, 450, 2] > overlay[450, 450, 0]


def test_no_positive_evidence_returns_none():
    model = _model(np.array([[0.0, 0.0]]), np.array([5.0, 0.0]))
    assert grad_cam_overlay(model, _image()) is None
