from __future__ import annotations

from pathlib import Path

from conftest import make_record
from rad_ai_sentinel.analysis import _subgroup_status
from rad_ai_sentinel.metrics.binary import compute_binary_metrics
from rad_ai_sentinel.report import generate


class _RecordingPdf:
    def __init__(self) -> None:
        self.fonts: list[tuple[str, str, str, bool]] = []

    def add_font(self, family: str, style: str, path: str, *, uni: bool) -> None:
        self.fonts.append((family, style, path, uni))


def test_synthetic_record_uses_inclusive_half_threshold() -> None:
    record = make_record(1, y_true=1, y_pred_proba=0.5)
    assert record["y_pred_binary"] == 1


def test_subgroup_status_checks_metrics_beyond_sensitivity() -> None:
    metrics = compute_binary_metrics([1, 1], [1, 1])
    assert metrics.sensitivity.estimate == 1.0
    assert _subgroup_status(metrics) == "insufficient_data"


def test_font_registration_falls_back_for_incomplete_family(
    tmp_path: Path,
    monkeypatch,
) -> None:
    regular = tmp_path / "DejaVuSans.ttf"
    regular.write_bytes(b"font")
    monkeypatch.setattr(generate, "_find_dejavu_sans", lambda: regular)
    pdf = _RecordingPdf()

    assert generate._register_fonts(pdf) == "Helvetica"
    assert pdf.fonts == []


def test_font_registration_uses_complete_family(tmp_path: Path, monkeypatch) -> None:
    names = (
        "DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans-Oblique.ttf",
        "DejaVuSans-BoldOblique.ttf",
    )
    for name in names:
        (tmp_path / name).write_bytes(b"font")
    regular = tmp_path / "DejaVuSans.ttf"
    monkeypatch.setattr(generate, "_find_dejavu_sans", lambda: regular)
    pdf = _RecordingPdf()

    assert generate._register_fonts(pdf) == "DejaVu"
    assert [style for _, style, _, _ in pdf.fonts] == ["", "B", "I", "BI"]
