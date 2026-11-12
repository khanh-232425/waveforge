import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[2] / "src/waveforge/ui/app.py")


def test_shell_and_validation():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception


def test_job_monitor_errors_and_cancellation(tmp_path):
    from waveforge.config import PipelineConfig
    from waveforge.datasets import import_paths
    from waveforge.datasets.jobs import JobOptions, append_json, prepare_job
    from waveforge.datasets.worker import execute
    from waveforge.exports import TensorWriter

    source = tmp_path / "source.wav"
    sf.write(source, np.zeros(1600), 16000)
    root = prepare_job(
        tmp_path / "job", import_paths([source]), PipelineConfig(), JobOptions(), ratios=(1, 0, 0)
    )
    append_json(root / "errors.jsonl", {"error": "Test diagnostic: decoder unavailable"})
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.session_state.job_root = str(root)
    app.run()
    assert any("decoder unavailable" in error.value for error in app.error)
    next(w for w in app.button if w.label == "Cancel at next item boundary").click().run()
    assert (root / "cancel.request").exists()
    execute(root, TensorWriter(root, "npz"))
    app.run()
    assert any("Job: cancelled" in text.value for text in app.markdown)
    assert not app.exception


def test_dataset_ui_submission_polling_export_and_immutable_job(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    sf.write(source / "audio.wav", np.sin(np.arange(1600) * 0.2), 16000)
    output = tmp_path / "dataset"
    app = AppTest.from_file(APP, default_timeout=60).run()
    next(w for w in app.text_input if w.label == "Directory or manifest path").set_value(
        str(source)
    )
    next(w for w in app.button if w.label == "Validate dataset inputs").click().run()
    for label, value in [
        ("Train fraction", 1.0),
        ("Validation fraction", 0.0),
        ("Test fraction", 0.0),
    ]:
        next(w for w in app.number_input if w.label == label).set_value(value)
    next(
        w for w in app.text_input if w.label == "New output directory (must not already exist)"
    ).set_value(str(output))
    app.run()
    next(w for w in app.button if w.label == "Start dataset job").click().run()
    assert not app.exception
    snapshot = (output / "job.json").read_text()
    next(w for w in app.number_input if w.label == "Root seed (change to reroll)").set_value(
        9
    ).run()
    assert (output / "job.json").read_text() == snapshot
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        app.run()
        status = json.loads((output / "status.json").read_text())
        if status["state"] not in {"pending", "running"}:
            break
        time.sleep(0.1)
    assert status["state"] == "completed" and status["items_completed"] == 2
    assert not app.exception
    assert len((output / "manifest.jsonl").read_text().splitlines()) == 2
    assert any("Exported items: 2" in text.value for text in app.markdown)
    assert len(list(output.glob("process.json"))) == 1


def test_preview_stale_stage_selection_and_reruns(tmp_path):
    path = tmp_path / "preview.wav"
    sf.write(path, np.sin(np.arange(1600) * 0.2).astype(np.float32), 16000)
    app = AppTest.from_file(APP, default_timeout=60).run()
    next(w for w in app.text_input if w.label == "Local audio/video path").set_value(str(path))
    next(w for w in app.text_input if w.label == "Ordered stage IDs (comma separated)").set_value(
        "fade,specaugment"
    )
    app.run()
    next(w for w in app.button if w.label == "Process preview").click().run()
    assert not app.exception
    expected = app.session_state.preview.features.values.copy()
    next(w for w in app.selectbox if w.label == "Inspect stage").select("specaugment").run()
    assert not app.exception
    np.testing.assert_array_equal(app.session_state.preview.features.values, expected)
    destination = tmp_path / "preview-export"
    next(w for w in app.text_input if w.label == "New preview export directory").set_value(
        str(destination)
    )
    app.run()
    next(w for w in app.button if w.label == "Export preview tensors").click().run()
    assert json.loads((destination / "report.json").read_text())["state"] == "completed"
    assert not app.exception
    next(w for w in app.number_input if w.label == "Root seed (change to reroll)").set_value(
        12
    ).run()
    assert any("stale" in w.value for w in app.warning)
    assert next(w for w in app.button if w.label == "Export preview tensors").disabled
    np.testing.assert_array_equal(app.session_state.preview.features.values, expected)
    assert [tab.label for tab in app.tabs] == [
        "Import",
        "Pipeline",
        "Inspector",
        "Dataset Builder",
        "Export",
    ]
    fft = next(w for w in app.number_input if w.label == "FFT size (samples)")
    fft.set_value(16).run()
    assert any("win_length" in error.value for error in app.error)
    assert not app.exception
