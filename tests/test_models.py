from datetime import date

import pytest
from sqlalchemy.exc import IntegrityError

from app.models import Patient, Prediction, Report, Scan, User
from app.imaging.cxr import MODEL_INPUT_SIZE, resize_model_gray
from training import train_cxr
from training.train_cxr import freeze_backbone, unfreeze_top_block
import numpy as np


def _user(email="ada@example.com", **kwargs):
    payload = dict(
        name="Ada Lovelace",
        email=email,
        password_hash="not-a-real-hash-yet",
        role="user",
    )
    payload.update(kwargs)
    return User(**payload)


def _chain(session, user=None):
    user = user or _user()
    patient = Patient(user=user, name="Pat Example", external_id="P-1", sex="F", date_of_birth=date(1990, 1, 2))
    scan = Scan(
        patient=patient,
        modality="chest_xray",
        original_filename="cxr.png",
        stored_name="abc123",
        mime_type="image/png",
        byte_size=1200,
        storage_path="instance/uploads/abc123.png",
    )
    prediction = Prediction(scan=scan, model_status="not_loaded")
    report_a = Report(prediction=prediction, pdf_path="instance/reports/a.pdf")
    report_b = Report(prediction=prediction, pdf_path="instance/reports/b.pdf")
    session.add(user)
    session.commit()
    return user, patient, scan, prediction, report_a, report_b


def test_chain_is_user_patient_scan_prediction_reports(session):
    user, patient, scan, prediction, report_a, report_b = _chain(session)

    assert patient.user is user
    assert user.patients == [patient]
    assert scan.patient is patient
    assert patient.scans == [scan]
    assert scan.prediction is prediction
    assert prediction.scan is scan
    assert {report_a, report_b} <= set(prediction.reports)
    assert report_a.prediction is prediction
    assert prediction.primary_finding is None
    assert prediction.confidence is None
    assert prediction.model_status == "not_loaded"


def test_one_prediction_per_scan(session):
    _user_row, _patient, scan, _prediction, _a, _b = _chain(session)
    session.add(Prediction(scan=scan, model_status="ok"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_duplicate_email_is_rejected(session):
    session.add(_user())
    session.commit()
    session.add(_user())
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_inactive_flag_round_trips(session):
    user = _user(email="off@example.com", is_active=False, role="admin")
    session.add(user)
    session.commit()
    fresh = session.get(User, user.id)
    assert fresh.is_active is False
    assert fresh.role == "admin"


def test_invalid_role_modality_and_status_are_rejected(session):
    user = _user(email="bad-role@example.com", role="superuser")
    session.add(user)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    user = _user(email="ok-role@example.com")
    patient = Patient(user=user, name="Pat")
    scan = Scan(
        patient=patient,
        modality="ct",
        original_filename="a.png",
        stored_name="name-1",
        mime_type="image/png",
        byte_size=10,
        storage_path="instance/uploads/name-1.png",
    )
    session.add(scan)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    user = _user(email="ok-role-2@example.com")
    patient = Patient(user=user, name="Pat")
    scan = Scan(
        patient=patient,
        modality="brain_mri",
        original_filename="a.dcm",
        stored_name="name-2",
        mime_type="application/dicom",
        byte_size=10,
        storage_path="instance/uploads/name-2.dcm",
    )
    Prediction(scan=scan, model_status="guessed")
    session.add(scan)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_deleting_user_removes_patients_scans_predictions_and_reports(session):
    user, patient, scan, prediction, report_a, _report_b = _chain(session)
    ids = (user.id, patient.id, scan.id, prediction.id, report_a.id)
    session.delete(user)
    session.commit()
    assert session.get(User, ids[0]) is None
    assert session.get(Patient, ids[1]) is None
    assert session.get(Scan, ids[2]) is None
    assert session.get(Prediction, ids[3]) is None
    assert session.get(Report, ids[4]) is None


def test_deleting_prediction_removes_reports_and_keeps_the_scan(session):
    _user_row, _patient, scan, prediction, report_a, _report_b = _chain(session)
    scan_id = scan.id
    report_id = report_a.id
    session.delete(prediction)
    session.commit()
    assert session.get(Scan, scan_id) is not None
    assert session.get(Prediction, prediction.id) is None
    assert session.get(Report, report_id) is None


def test_user_loader_reads_the_row(app, session):
    user = _user(email="loader@example.com")
    session.add(user)
    session.commit()
    loaded = app.login_manager._user_callback(str(user.id))
    assert loaded.email == "loader@example.com"
    assert app.login_manager._user_callback("99999") is None
    assert app.login_manager._user_callback("nope") is None


def test_cxr_model_resize_is_224_and_keeps_source_shape():
    source = np.zeros((512, 512), dtype=np.uint8)
    resized = resize_model_gray(source)
    assert source.shape == (512, 512)
    assert resized.shape == (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE) == (224, 224)


def test_freeze_and_unfreeze_train_head_then_conv5_without_batchnorm():
    class GlobalAveragePooling2D:
        name = "global_average_pooling2d"
        trainable = True
    class BatchNormalization:
        name = "conv5_batch_normalization"
        trainable = True
    class Layer:
        def __init__(self, name):
            self.name, self.trainable = name, True
    class Model:
        layers = [Layer("conv1_conv"), BatchNormalization(), Layer("conv5_block3_out"), GlobalAveragePooling2D(), Layer("dense"), Layer("dropout"), Layer("dense_1")]
    model = Model()
    freeze_backbone(model)
    assert [layer.trainable for layer in model.layers] == [False, False, False, True, True, True, True]
    unfreeze_top_block(model)
    assert model.layers[0].trainable is False
    assert model.layers[1].trainable is False
    assert model.layers[2].trainable is True
    assert all(layer.trainable for layer in model.layers[3:])


def test_training_stages_freeze_before_head_fit_then_run_one_fine_tune(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    events = []
    class Checkpoint:
        def __init__(self, *args, **kwargs): pass
    fake_tf = SimpleNamespace(keras=SimpleNamespace(callbacks=SimpleNamespace(ModelCheckpoint=Checkpoint)))
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    monkeypatch.setattr(train_cxr, "EPOCHS", 1)
    monkeypatch.setattr(train_cxr, "compile_for", lambda model, lr: events.append(("compile", lr)))

    class Layer:
        def __init__(self, name): self.name, self.trainable = name, True
    class GlobalAveragePooling2D(Layer):
        def __init__(self): super().__init__("global_average_pooling2d")
    class Model:
        layers = [Layer("conv1_conv"), Layer("conv5_block3_out"), GlobalAveragePooling2D(), Layer("dense"), Layer("dropout"), Layer("dense_1")]
        def fit(self, *args, **kwargs):
            events.append(("fit", self.layers[0].trainable, self.layers[1].trainable))
            return object()
        def save(self, path): open(path, "wb").close()
    model = Model()
    train_cxr.run_training_stages(model, [], [], tmp_path)
    assert events == [("compile", train_cxr.HEAD_LEARNING_RATE), ("fit", False, False),
                      ("compile", train_cxr.FINE_TUNE_LEARNING_RATE), ("fit", False, True)]


def test_training_resume_starts_at_saved_stage_and_epoch(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "resume.json").write_text(json.dumps({"stage": "head", "epoch": 1}), encoding="utf-8")
    (checkpoint_dir / "head.keras").touch()
    events = []
    class Checkpoint:
        def __init__(self, *args, **kwargs): pass
    class GlobalAveragePooling2D:
        name = "global_average_pooling2d"
        trainable = True
    class Layer:
        def __init__(self, name): self.name, self.trainable = name, True
    class Model:
        layers = [Layer("conv1_conv"), Layer("conv5_block3_out"), GlobalAveragePooling2D(), Layer("dense"), Layer("dropout"), Layer("dense_1")]
        def fit(self, *args, **kwargs):
            events.append(kwargs["initial_epoch"])
            return object()
        def save(self, path): open(path, "wb").close()
    loaded = Model()
    fake_tf = SimpleNamespace(keras=SimpleNamespace(callbacks=SimpleNamespace(ModelCheckpoint=Checkpoint), models=SimpleNamespace(load_model=lambda path: loaded)))
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    monkeypatch.setattr(train_cxr, "EPOCHS", 2)
    monkeypatch.setattr(train_cxr, "compile_for", lambda *args: None)
    _model, _history = train_cxr.run_training_stages(Model(), [], [], checkpoint_dir, resume=True)
    assert events == [1, 0, 1]
