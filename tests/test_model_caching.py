from types import SimpleNamespace


def test_cxr_model_loader_caches_and_reloads_when_file_changes(tmp_path, monkeypatch):
    import sys
    from app.imaging import cxr

    model_path = tmp_path / "cxr.keras"
    model_path.write_bytes(b"one")
    loaded = []
    model = object()
    fake_tf = SimpleNamespace(keras=SimpleNamespace(models=SimpleNamespace(load_model=lambda path: loaded.append(path) or model)))
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    cxr._MODEL_CACHE.clear()
    assert cxr.load_saved_model(model_path) is model
    assert cxr.load_saved_model(model_path) is model
    assert len(loaded) == 1
    model_path.write_bytes(b"two")
    assert cxr.load_saved_model(model_path) is model
    assert len(loaded) == 2


def test_pneumonia_loader_caches_and_reloads_when_model_changes(tmp_path, monkeypatch):
    import json
    import sys
    from app.imaging import pneumonia

    model_path = tmp_path / "pneumonia.keras"
    metrics_path = tmp_path / "metrics.json"
    model_path.write_bytes(b"one")
    metrics_path.write_text(json.dumps({"threshold": 0.5, "adult": {"sensitivity": 0.8, "specificity": 0.9}, "child": {"sensitivity": 0.7, "specificity": 0.6}}), encoding="utf-8")
    loaded = []
    model = SimpleNamespace(output_shape=(None, 1))
    fake_tf = SimpleNamespace(keras=SimpleNamespace(models=SimpleNamespace(load_model=lambda path: loaded.append(path) or model)))
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    pneumonia._ARTIFACT_CACHE.clear()
    pneumonia._MODEL_CACHE.clear()
    assert pneumonia.load_artifacts(model_path, metrics_path)[0] is model
    assert pneumonia.load_artifacts(model_path, metrics_path)[0] is model
    assert len(loaded) == 1
    model_path.write_bytes(b"two")
    assert pneumonia.load_artifacts(model_path, metrics_path)[0] is model
    assert len(loaded) == 2
