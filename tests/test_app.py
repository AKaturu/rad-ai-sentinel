from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = (
    Path(__file__).parents[1] / "src" / "rad_ai_sentinel" / "app" / "main.py"
)


def test_dashboard_renders_synthetic_monitoring(monkeypatch) -> None:
    monkeypatch.setenv("RAD_AI_SENTINEL_APP_RESAMPLES", "5")

    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not app.exception
    assert app.title[0].value == "rad-ai-sentinel"
    assert [tab.label for tab in app.tabs] == [
        "Overview",
        "Calibration",
        "Subgroups",
        "Drift",
        "Missing Data",
        "Versions",
        "Report",
    ]
    metric_labels = {item.label for item in app.metric}
    assert {"Studies", "AUROC", "AUPRC", "Sensitivity", "PSI"} <= metric_labels
