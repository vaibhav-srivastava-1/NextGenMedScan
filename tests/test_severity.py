from pathlib import Path

import pytest

from app.severity import (
    ALLOWED_BANDS,
    CLINICALLY_VALIDATED,
    NOT_VALIDATED_BANNER,
    describe_severity,
    severity_for,
)


def test_module_is_marked_not_clinically_validated():
    assert CLINICALLY_VALIDATED is False
    assert "NOT CLINICALLY VALIDATED" in NOT_VALIDATED_BANNER
    source = Path("app/severity.py").read_text(encoding="utf-8")
    assert "NOT CLINICALLY VALIDATED" in source
    assert "CLINICALLY_VALIDATED = False" in source


def test_refuses_to_present_a_clinical_claim():
    with pytest.raises(RuntimeError, match="not clinically validated"):
        severity_for("Pneumonia", 0.99, clinically_validated=True)


def test_bands_follow_the_single_config():
    assert severity_for("No finding", 0.99) == "none"
    assert severity_for("Pneumonia", 0.75) == "high"
    assert severity_for("Pneumonia", 0.45) == "moderate"
    assert severity_for("Atelectasis", 0.44) == "low"
    assert severity_for("Cardiomegaly", 0.0) == "low"
    assert severity_for(None, None) == "unavailable"
    assert severity_for("  ", 0.9) == "unavailable"
    assert severity_for("Nodule / mass", None) == "unavailable"


def test_confidence_outside_unit_interval_is_rejected():
    with pytest.raises(ValueError):
        severity_for("Infiltration", 1.01)
    with pytest.raises(ValueError):
        severity_for("Infiltration", -0.01)


def test_description_keeps_the_banner_and_only_band_tokens():
    text = describe_severity("high")
    assert text.startswith("high. ")
    assert "NOT CLINICALLY VALIDATED" in text
    assert "diagnosis" in text.lower()
    for band in ALLOWED_BANDS:
        describe_severity(band)
    with pytest.raises(ValueError):
        describe_severity("confirmed diagnosis")


def test_thresholds_live_only_in_the_severity_module():
    hits = []
    for path in Path("app").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "0.75" in text or "0.45" in text:
            hits.append(path.name)
    assert hits == ["severity.py"]
