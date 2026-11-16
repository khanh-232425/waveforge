import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest

from waveforge.config import Output, PipelineConfig
from waveforge.datasets import record
from waveforge.jobs import status
from waveforge.state import Editor

APP = Path(__file__).resolve().parents[1] / "app.py"


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_empty_data_gate_and_library(monkeypatch, tmp_path):
    monkeypatch.setenv("WAVEFORGE_DATA", str(tmp_path / "app-data"))
    app = AppTest.from_file(str(APP)).run(timeout=30)
    assert not app.exception
    assert button(app, "Continue to pipelines →").disabled
    app.session_state.screen = 1
    app.run()
    button(app, "＋ New pipeline").click().run()
    assert not app.exception
    assert app.session_state.screen == 2
    assert app.session_state.editor.dirty
    assert button(app, "Save augmentation").disabled
    app.toggle[0].set_value(True).run()
    assert app.session_state.editor.pending
    assert not button(app, "Save augmentation").disabled
    assert button(app, "Save pipeline…").disabled
    button(app, "Save augmentation").click().run()
    assert not app.session_state.editor.pending
    button(app, "Save pipeline…").click().run()
    assert not list((tmp_path / "app-data" / "pipelines").glob("*.json"))
    button(app, "Cancel").click().run()
    assert app.session_state.editor.dirty
    button(app, "Save pipeline…").click().run()
    button(app, "Confirm save").click().run()
    assert not app.exception
    assert not app.session_state.editor.dirty


def test_review_run_cancel_does_not_submit(monkeypatch, tmp_path):
    monkeypatch.setenv("WAVEFORGE_DATA", str(tmp_path / "app-data"))
    path = tmp_path / "tone.wav"
    sf.write(path, np.sin(np.arange(4000) * 0.03), 16000)
    app = AppTest.from_file(str(APP)).run()
    app.session_state.records = [record(path)]
    app.session_state.editor = Editor(PipelineConfig(output=Output(split_ratios=(1, 0, 0))))
    app.session_state.screen = 3
    app.run(timeout=30)
    assert not app.exception
    button(app, "Review and confirm run…").click().run()
    assert not app.exception
    assert not list((tmp_path / "app-data" / "runs").glob("*"))
    button(app, "Cancel run confirmation").click().run()
    assert app.session_state.screen == 3


def test_invalid_pipeline_information_blocks_persistence(monkeypatch, tmp_path):
    monkeypatch.setenv("WAVEFORGE_DATA", str(tmp_path / "app-data"))
    app = AppTest.from_file(str(APP)).run()
    app.session_state.editor = Editor(PipelineConfig(seed=2**60))
    app.session_state.screen = 2
    app.run()
    assert not app.exception  # large valid seeds are edited losslessly as integer text
    next(t for t in app.text_input if t.label == "Pipeline name").set_value("").run()
    assert button(app, "Save pipeline…").disabled
    assert app.session_state.workspace_invalid
    next(t for t in app.text_input if t.label == "Pipeline name").set_value("Valid name").run()
    assert not button(app, "Save pipeline…").disabled


def test_five_screen_end_to_end(monkeypatch, tmp_path):
    monkeypatch.setenv("WAVEFORGE_DATA", str(tmp_path / "app-data"))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    sf.write(inputs / "tone.wav", np.sin(np.arange(4000) * 0.03).astype(np.float32), 16000)
    app = AppTest.from_file(str(APP)).run(timeout=30)
    next(t for t in app.text_input if t.label == "Local dataset folder").set_value(
        str(inputs)
    ).run()
    button(app, "Scan and validate folder").click().run(timeout=30)
    assert not app.exception
    assert len(app.session_state.records) == 1
    button(app, "Continue to pipelines →").click().run()
    button(app, "＋ New pipeline").click().run()
    # Configure the single-source experiment through the actual output controls.
    next(n for n in app.number_input if n.label == "Train fraction").set_value(1.0)
    next(n for n in app.number_input if n.label == "Validation fraction").set_value(0.0)
    next(n for n in app.number_input if n.label == "Test fraction").set_value(0.0)
    button(app, "Apply output").click().run()
    button(app, "FadeOutIn").click().run()
    next(t for t in app.toggle if t.label == "Enable technique").set_value(True).run()
    button(app, "Save augmentation").click().run()
    button(app, "Save pipeline…").click().run()
    button(app, "Confirm save").click().run()
    button(app, "Generate preview").click().run(timeout=90)
    assert not app.exception
    assert "preview" in app.session_state
    button(app, "Run pipeline →").click().run()
    button(app, "Review and confirm run…").click().run()
    button(app, "Confirm and start processing").click().run(timeout=30)
    assert not app.exception
    assert app.session_state.screen == 4, [error.value for error in app.error]
    job = Path(app.session_state.job)
    deadline = time.monotonic() + 90
    while status(job)["state"] in ("pending", "running") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert status(job)["state"] == "completed", (job / "worker.log").read_text()
    app.run(timeout=30)
    assert not app.exception
    rows = [json.loads(line) for line in (job / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    from waveforge.exports import load_tensor

    augmented = next(row for row in rows if row["variant"] == 0)
    np.testing.assert_array_equal(
        load_tensor(job / augmented["artifact"]), app.session_state.preview[2].features.values
    )
    button(app, "Recompute original and intermediate comparisons").click().run(timeout=30)
    assert not app.exception
