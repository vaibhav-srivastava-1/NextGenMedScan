"""Display bands for findings.

NOT CLINICALLY VALIDATED. Research prototype thresholds only.
These bands are not a diagnosis, not triage, and not a clinical claim.
"""

from __future__ import annotations

CLINICALLY_VALIDATED = False

NOT_VALIDATED_BANNER = (
    "NOT CLINICALLY VALIDATED — research prototype thresholds only. "
    "Not for diagnosis, triage, or treatment."
)

# First matching minimum wins. Edit bands only in this file.
_BANDS: tuple[tuple[float, str], ...] = (
    (0.75, "high"),
    (0.45, "moderate"),
    (0.0, "low"),
)

NO_FINDING = "No finding"
ALLOWED_BANDS = frozenset({"none", "low", "moderate", "high", "unavailable"})


def severity_for(
    finding: str | None,
    confidence: float | None,
    *,
    clinically_validated: bool = False,
) -> str:
    """Return a display band token. Refuses any request to mark the band validated."""
    if clinically_validated or CLINICALLY_VALIDATED:
        raise RuntimeError(
            "Severity rules are not clinically validated and cannot be presented as such."
        )
    if finding is None or not str(finding).strip() or confidence is None:
        return "unavailable"
    if finding == NO_FINDING:
        return "none"
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        raise ValueError("confidence must be a number from 0 to 1")
    if confidence < 0 or confidence > 1:
        raise ValueError("confidence must be between 0 and 1")
    for minimum, band in _BANDS:
        if confidence >= minimum:
            return band
    return "unavailable"


def describe_severity(band: str) -> str:
    """Attach the research-only banner. The band is never a clinical grade."""
    if band not in ALLOWED_BANDS:
        raise ValueError(f"unknown severity band: {band}")
    return f"{band}. {NOT_VALIDATED_BANNER}"
