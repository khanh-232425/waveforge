"""Guided desktop workflow. All numerical work is delegated to the core engine."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from pydantic import TypeAdapter

from waveforge.audio import content_hash, decode, preprocess, probe
from waveforge.config import Features, PipelineConfig, Stage
from waveforge.datasets import DatasetRecord, import_manifest, segments
from waveforge.exports import load_tensor
from waveforge.features import extract
from waveforge.jobs import cancel, prepare_request, status, submit
from waveforge.persistence import PipelineStore
from waveforge.pipeline import execute
from waveforge.state import Editor
from waveforge.visualization import feature_figure, statistics, waveform_figure

NAMES = {
    "speed": "Speed perturbation",
    "stretch": "Time stretching",
    "noise": "White noise",
    "rir": "Room impulse response",
    "fade": "FadeOutIn",
    "features": "Feature extraction",
    "specaugment": "SpecAugment",
}
SCREENS = ("Data selection", "Pipeline library", "Workspace", "Review & run", "Results")
DATA = Path(os.environ.get("WAVEFORGE_DATA", str(Path.cwd() / ".cache" / "waveforge"))).resolve()


def store() -> PipelineStore:
    return PipelineStore(DATA / "pipelines")


def jump(screen: int) -> None:
    st.session_state.screen = screen
    st.rerun()


def bump() -> None:
    st.session_state.epoch += 1


def open_dialog(kind: str, *arguments) -> None:
    st.session_state.confirmation_dialog = (kind, arguments)
    st.rerun()


def close_dialog() -> None:
    st.session_state.pop("confirmation_dialog", None)
    st.rerun()


def pending_settings() -> bool:
    return bool(
        st.session_state.get("pending_preprocessing")
        or st.session_state.get("pending_output")
        or st.session_state.get("workspace_invalid")
    )


def fail(error: Exception) -> None:
    st.error(str(error))


def selected_records() -> list[DatasetRecord]:
    return st.session_state.get("records", [])


def open_editor(config: PipelineConfig, identifier: str | None = None) -> None:
    current = st.session_state.get("editor")
    if current is not None and (current.pending or current.dirty):
        st.error(
            "The current draft has changes. Return to Workspace to save or explicitly discard it."
        )
        return
    st.session_state.editor = Editor(config, config if identifier else None, identifier)
    bump()
    jump(2)


@st.dialog("Save pipeline", dismissible=False)
def save_dialog(token: str) -> None:
    editor = st.session_state.editor
    before = editor.saved.model_dump(mode="json") if editor.saved else {}
    after = editor.draft.model_dump(mode="json")
    st.write("Confirm saving this configuration to the pipeline library.")
    changes = {key: value for key, value in after.items() if before.get(key) != value}
    st.write("Changed sections: " + ", ".join(key.replace("_", " ") for key in changes))
    st.write(" → ".join(NAMES[s.kind] for s in editor.draft.stages if s.enabled))
    with st.expander("Inspect configuration changes"):
        st.json(changes, expanded=False)
    left, right = st.columns(2)
    if left.button("Confirm save", type="primary", key="confirm_save"):
        try:
            editor.save(store(), token)
            close_dialog()
        except Exception as error:
            fail(error)
    if right.button("Cancel", key="cancel_save"):
        close_dialog()


@st.dialog("Delete pipeline", dismissible=False)
def delete_dialog(identifier: str, config: PipelineConfig) -> None:
    st.write(f"Delete “{config.name}” from the saved library?")
    if st.button("Confirm deletion", type="primary"):
        try:
            store().delete(identifier, config.identity())
            editor = st.session_state.get("editor")
            if editor and editor.identifier == identifier:
                editor.saved, editor.identifier = None, None
            close_dialog()
        except Exception as error:
            fail(error)
    if st.button("Cancel deletion"):
        close_dialog()


@st.dialog("Discard current draft", dismissible=False)
def discard_dialog() -> None:
    st.warning("This discards unapplied stage edits and all unsaved pipeline changes.")
    if st.button("Confirm discard", type="primary"):
        editor = st.session_state.editor
        st.session_state.editor = (
            Editor(editor.saved, editor.saved, editor.identifier) if editor.saved else None
        )
        bump()
        st.session_state.workspace_invalid = False
        st.session_state.pending_preprocessing = False
        st.session_state.pending_output = False
        st.session_state.pop("confirmation_dialog", None)
        jump(1)
    if st.button("Keep editing"):
        close_dialog()


def validate_candidates(items: list[dict]) -> list[dict]:
    validated = []
    for item in items:
        row = dict(item)
        try:
            audio, metadata = decode(Path(row["path"]), int(row.get("track", 0)))
            del audio
            row.update(
                eligible=True,
                error="",
                duration=metadata["duration"],
                sample_rate=metadata["sample_rate"],
                channels=metadata["channels"],
                tracks=len(probe(Path(row["path"]))),
                content_hash=metadata["content_hash"],
            )
        except Exception as error:
            row.update(
                eligible=False, error=str(error), duration=0.0, sample_rate=0, channels=0, tracks=0
            )
        row.setdefault("include", row["eligible"])
        validated.append(row)
    return validated


def data_screen() -> None:
    st.title("Start with your recordings")
    st.caption("01 / DATA SELECTION · Decode, validate, and choose eligible sources.")
    uploads, local, manifest = st.tabs(
        ["Upload recordings", "Local folder", "CSV / JSONL manifest"]
    )
    with uploads:
        files = st.file_uploader(
            "Audio or video files",
            accept_multiple_files=True,
            help="WAV, MP3, FLAC, M4A, MP4 and other decoder-supported containers.",
        )
        if st.button("Validate uploads", disabled=not files):
            candidates = []
            for uploaded in files or []:
                data = uploaded.getvalue()
                digest = hashlib.sha256(data).hexdigest()
                path = DATA / "uploads" / digest / Path(uploaded.name).name
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(data)
                candidates.append({"path": str(path), "track": 0})
            with st.spinner("Decoding uploaded recordings…"):
                st.session_state.candidates = validate_candidates(candidates)
            bump()
    with local:
        directory = st.text_input(
            "Local dataset folder", help="Read-only input. Files are never changed."
        )
        recursive = st.checkbox("Include subfolders", value=True)
        if st.button("Scan and validate folder", disabled=not directory):
            try:
                folder = Path(directory).expanduser().resolve()
                if not folder.is_dir():
                    raise ValueError("Choose an existing folder")
                paths = sorted(
                    p
                    for p in (folder.rglob("*") if recursive else folder.glob("*"))
                    if p.is_file()
                    and not any(part.startswith(".") for part in p.relative_to(folder).parts)
                )
                if len(paths) > 10000:
                    raise ValueError("Folder has more than 10,000 files; import a scoped manifest")
                with st.spinner("Checking files one at a time…"):
                    st.session_state.candidates = validate_candidates(
                        [{"path": str(p), "track": 0} for p in paths]
                    )
                bump()
            except Exception as error:
                fail(error)
    with manifest:
        manifest_path = st.text_input(
            "Manifest file path",
            help="Relative audio paths resolve against the manifest directory.",
        )
        st.caption(
            "Required: path. Optional: source_id, group_id, label, transcript, split, track. Untimed annotations only."
        )
        if st.button("Import and validate manifest", disabled=not manifest_path):
            try:
                records = import_manifest(Path(manifest_path).expanduser())
                with st.spinner("Validating manifest audio…"):
                    st.session_state.candidates = validate_candidates(
                        [r.model_dump(mode="json") for r in records]
                    )
                bump()
            except Exception as error:
                fail(error)
    candidates = st.session_state.get("candidates", [])
    if candidates:
        rows = [
            {
                "include": r.get("include", True),
                "filename": Path(r["path"]).name,
                "format": Path(r["path"]).suffix,
                "duration_s": r["duration"],
                "sample_rate": r["sample_rate"],
                "channels": r["channels"],
                "track": r.get("track", 0),
                "tracks": r["tracks"],
                "status": "🟢 Eligible" if r["eligible"] else "🔴 Ineligible",
                "error": r["error"],
            }
            for r in candidates
        ]
        edited = st.data_editor(
            rows,
            key=f"files-{st.session_state.epoch}",
            hide_index=True,
            disabled=[
                "filename",
                "format",
                "duration_s",
                "sample_rate",
                "channels",
                "tracks",
                "status",
                "error",
            ],
            column_config={"track": st.column_config.NumberColumn(min_value=0, step=1)},
        )
        changed_track = any(
            int(row["track"]) != int(old.get("track", 0))
            for row, old in zip(edited, candidates, strict=True)
        )
        if changed_track:
            st.warning("Track selection changed. Revalidate before continuing.")
        if st.button("Revalidate selected tracks"):
            for row, old in zip(edited, candidates, strict=True):
                old.update(track=int(row["track"]), include=row["include"])
            st.session_state.candidates = validate_candidates(candidates)
            bump()
            st.rerun()
        selected = []
        for row, old in zip(edited, candidates, strict=True):
            if row["include"] and old["eligible"] and not changed_track:
                fields = {
                    k: old[k]
                    for k in ("source_id", "group_id", "label", "transcript", "split", "track")
                    if k in old
                }
                fields.setdefault(
                    "source_id",
                    hashlib.sha256(old["path"].encode()).hexdigest()[:24]
                    + f"-{old.get('track', 0)}",
                )
                selected.append(
                    DatasetRecord(path=old["path"], content_hash=old["content_hash"], **fields)
                )
        st.session_state.records = selected
        st.caption(
            f"{len(selected)} eligible sources selected · Invalid files are excluded automatically."
        )
    else:
        st.info("Choose files, a local folder, or a manifest to begin.")
        st.session_state.records = []
    if st.button("Continue to pipelines →", type="primary", disabled=not selected_records()):
        jump(1)


def library_screen() -> None:
    st.title("Your processing library")
    st.caption("02 / PIPELINE SELECTION · Reusable recipes, independent of your dataset.")
    top, importing = st.columns([1, 2])
    if top.button("＋ New pipeline", type="primary"):
        open_editor(PipelineConfig())
    with importing:
        uploaded = st.file_uploader("Import pipeline JSON", type="json")
        if st.button("Open imported draft", disabled=uploaded is None) and uploaded is not None:
            try:
                open_editor(PipelineConfig.model_validate_json(uploaded.getvalue()))
            except Exception as error:
                fail(error)
    editor = st.session_state.get("editor")
    if editor:
        st.info(
            f"Current draft: {editor.draft.name}"
            + (" · unsaved changes" if editor.dirty else " · saved")
        )
        if st.button("Return to current draft"):
            jump(2)
    items = store().listing()
    if not items:
        st.info(
            "No saved pipelines yet. Create a pipeline or import a validated JSON configuration."
        )
    for identifier, config, load_error in items:
        if config is None:
            st.error(f"Cannot load {identifier}: {load_error}")
            continue
        with st.container(border=True):
            st.subheader(config.name)
            st.write(config.description or "No description")
            enabled = [NAMES[s.kind] for s in config.stages if s.enabled and s.kind != "features"]
            st.caption(
                f"{len(enabled)} enabled augmentations · Modified {datetime.fromtimestamp(store().path(identifier).stat().st_mtime):%Y-%m-%d %H:%M}"
            )
            st.write(" → ".join(NAMES[s.kind] for s in config.stages if s.enabled))
            a, b, c, d = st.columns(4)
            if a.button("Open", key=f"open-{identifier}"):
                open_editor(config, identifier)
            if b.button("Duplicate", key=f"duplicate-{identifier}"):
                data = config.model_dump(mode="json")
                data["name"] = config.name[:90] + " copy"
                open_editor(PipelineConfig.model_validate(data))
            c.download_button(
                "Export JSON",
                config.model_dump_json(indent=2),
                file_name=f"pipeline-{identifier}.json",
                mime="application/json",
                key=f"export-{identifier}",
            )
            if d.button("Delete", key=f"delete-{identifier}"):
                open_dialog("delete", identifier, config)


def parameter_editor(label: str, value: dict, key: str) -> dict:
    result = copy.deepcopy(value)
    result["mode"] = st.selectbox(
        f"{label} mode",
        ["fixed", "uniform", "choices"],
        index=["fixed", "uniform", "choices"].index(value["mode"]),
        key=key + "mode",
    )
    if result["mode"] == "fixed":
        result["value"] = st.number_input(
            label, value=float(value["value"]), key=key + "value", format="%.5f"
        )
    elif result["mode"] == "uniform":
        a, b = st.columns(2)
        result["minimum"] = a.number_input(
            f"{label} min", value=float(value["minimum"]), key=key + "min", format="%.5f"
        )
        result["maximum"] = b.number_input(
            f"{label} max", value=float(value["maximum"]), key=key + "max", format="%.5f"
        )
    else:
        choices = st.text_input(
            f"{label} choices (comma-separated)",
            value=", ".join(map(str, value["choices"])),
            key=key + "choices",
        )
        try:
            result["choices"] = [float(v.strip()) for v in choices.split(",")]
        except ValueError:
            result["choices"] = []
    return result


def stage_editor(editor: Editor) -> None:
    stage = next(s for s in editor.draft.stages if s.kind == editor.selected)
    data = copy.deepcopy(
        editor.edits if editor.edits is not None else stage.model_dump(mode="json")
    )
    prefix = f"stage-{st.session_state.epoch}-{stage.kind}-"
    st.subheader(NAMES[stage.kind])
    if stage.kind != "features":
        data["enabled"] = st.toggle(
            "Enable technique", value=data["enabled"], key=prefix + "enabled"
        )
        data["probability"] = st.slider(
            "Application probability",
            0.0,
            1.0,
            float(data["probability"]),
            key=prefix + "probability",
        )
    for field, value in list(data.items()):
        if field in ("kind", "enabled", "probability"):
            continue
        if isinstance(value, dict) and "mode" in value:
            data[field] = parameter_editor(field.replace("_", " ").title(), value, prefix + field)
    basic = {
        "speed": (),
        "stretch": (),
        "noise": ("mode",),
        "rir": ("path", "normalize", "tail"),
        "fade": ("segments",),
        "specaugment": (
            "time_masks",
            "frequency_masks",
            "time_width",
            "frequency_width",
            "fill",
            "constant",
        ),
        "features": ("representation", "n_fft", "win_length", "hop", "n_mels"),
    }[stage.kind]
    schema = type(stage).model_json_schema()

    def control(field: str) -> None:
        value = data[field]
        spec = schema["properties"][field]
        options = spec.get("enum")
        label = field.replace("_", " ").title()
        if options:
            data[field] = st.selectbox(
                label, options, index=options.index(value), key=prefix + field
            )
        elif isinstance(value, bool):
            data[field] = st.checkbox(label, value=value, key=prefix + field)
        elif isinstance(value, int):
            data[field] = st.number_input(label, value=value, step=1, key=prefix + field)
        elif isinstance(value, float):
            data[field] = st.number_input(label, value=value, format="%.8g", key=prefix + field)
        elif value is None or "anyOf" in spec:
            raw = st.text_input(
                label + " (blank = auto / disabled)",
                value="" if value is None else str(value),
                key=prefix + field,
            )
            try:
                data[field] = None if not raw.strip() else float(raw)
            except ValueError:
                data[field] = raw
        else:
            data[field] = st.text_input(label, value=value, key=prefix + field)

    for field in basic:
        control(field)
    with st.expander("Advanced settings", expanded=False):
        for field in data:
            if (
                field not in basic
                and field not in ("kind", "enabled", "probability")
                and not isinstance(data[field], dict)
            ):
                control(field)
    if stage.kind == "fade":
        st.caption(
            "Research defaults: 16 segments, ratio 0.02, probability 1. Linear ramps to zero; overlaps multiply. Intervals <4 samples skip."
        )
    if stage.kind == "specaugment":
        st.caption(
            "Shared channel masks on Mel/Log-Mel. Zero in dB is not silence. No waveform inversion is produced."
        )
    if stage.kind == "rir":
        st.caption(
            "Use your own licensed RIR audio. Mono broadcasts; otherwise channel counts must match."
        )
    editor.edits = data
    invalid = None
    try:
        TypeAdapter(Stage).validate_python(data)
    except ValueError as error:
        invalid = str(error)
        st.error(invalid)
        st.markdown(
            f"<style>.st-key-technique_{stage.kind} button {{border-color:#f87171;}}</style>",
            unsafe_allow_html=True,
        )
    left, right = st.columns(2)
    if left.button(
        "Save augmentation" if stage.kind != "features" else "Apply feature settings",
        type="primary" if editor.pending else "secondary",
        disabled=not editor.pending,
        key="apply_stage",
    ):
        try:
            if pending_settings():
                raise ValueError("Apply or discard preprocessing/output changes first")
            editor.apply()
            bump()
            st.rerun()
        except ValueError as error:
            fail(error)
    if right.button("Discard edits", disabled=not editor.pending, key="discard_stage"):
        editor.edits = None
        bump()
        st.rerun()
    if editor.pending:
        st.caption("Unapplied edits · Save applies them to the draft only.")


def configuration_form(editor: Editor, section: str) -> None:
    config = editor.draft
    value = config.preprocessing if section == "preprocessing" else config.output
    with st.expander(
        "Preprocessing" if section == "preprocessing" else "Output and dataset settings"
    ):
        st.caption(
            "Preprocessing order: trim → channels → resample → normalize."
            if section == "preprocessing"
            else "Length is samples for segmentation/waveforms and frames for feature pad/crop. Splits are assigned before derivatives."
        )
        settings = value.model_dump(mode="json")
        prefix = f"{section}-{st.session_state.epoch}-"
        if section == "preprocessing":
            preserve_rate = st.checkbox(
                "Preserve source sample rate",
                value=settings["sample_rate"] is None,
                key=prefix + "preserve",
            )
            settings["sample_rate"] = (
                None
                if preserve_rate
                else st.number_input(
                    "Target sample rate (Hz)",
                    min_value=1000,
                    max_value=384000,
                    value=settings["sample_rate"] or 16000,
                    key=prefix + "rate",
                )
            )
            options = ["preserve", "mono", "select"]
            settings["channels"] = st.selectbox(
                "Channels",
                options,
                index=options.index(settings["channels"]),
                key=prefix + "channels",
            )
            settings["channel_index"] = st.number_input(
                "Selected channel index (zero-based)",
                min_value=0,
                value=settings["channel_index"],
                key=prefix + "index",
            )
            settings["trim_start"] = st.number_input(
                "Trim start (s)",
                min_value=0.0,
                value=float(settings["trim_start"]),
                key=prefix + "start",
            )
            whole_end = st.checkbox(
                "Keep through end of recording",
                value=settings["trim_end"] is None,
                key=prefix + "whole",
            )
            settings["trim_end"] = (
                None
                if whole_end
                else st.number_input(
                    "Trim end (s)",
                    min_value=0.001,
                    value=float(settings["trim_end"] or 1),
                    key=prefix + "end",
                )
            )
            options = ["none", "peak", "rms"]
            settings["normalization"] = st.selectbox(
                "Waveform normalization",
                options,
                index=options.index(settings["normalization"]),
                key=prefix + "norm",
            )
            settings["target"] = st.number_input(
                "Target linear amplitude",
                min_value=0.000001,
                max_value=1.0,
                value=float(settings["target"]),
                key=prefix + "amplitude",
            )
        else:
            for field, options in (
                ("format", ["npy", "npz", "pt"]),
                ("representation", ["features", "waveform"]),
                ("length_policy", ["variable", "pad", "crop", "segment"]),
            ):
                settings[field] = st.selectbox(
                    field.replace("_", " ").title(),
                    options,
                    index=options.index(settings[field]),
                    key=prefix + field,
                )
            settings["variants"] = st.number_input(
                "Augmented variants per source",
                min_value=0,
                max_value=100,
                value=settings["variants"],
                key=prefix + "variants",
            )
            settings["baseline"] = st.checkbox(
                "Include unaugmented baseline", value=settings["baseline"], key=prefix + "baseline"
            )
            settings["training_only"] = st.checkbox(
                "Augment training split only",
                value=settings["training_only"],
                key=prefix + "trainonly",
            )
            settings["split_ratios"] = [
                st.number_input(
                    label + " fraction",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(ratio),
                    key=prefix + label,
                )
                for label, ratio in zip(
                    ("Train", "Validation", "Test"), settings["split_ratios"], strict=True
                )
            ]
            st.caption(
                "For a single-source experiment use 1 / 0 / 0. Requested nonempty splits require independent source groups."
            )
            settings["split_seed"] = st.number_input(
                "Split seed", min_value=0, value=settings["split_seed"], key=prefix + "splitseed"
            )
            settings["length"] = st.number_input(
                "Target length", min_value=1, value=settings["length"], key=prefix + "length"
            )
        pending = settings != value.model_dump(mode="json")
        if pending:
            st.warning(
                "These settings have unapplied changes. Apply them before previewing or running."
            )
        st.session_state[f"pending_{section}"] = pending
        if st.button(
            "Discard unapplied " + section, disabled=not pending, key=f"discard-{section}"
        ):
            st.session_state[f"pending_{section}"] = False
            for key in list(st.session_state):
                if str(key).startswith(prefix):
                    del st.session_state[key]
            st.rerun()
        if st.button("Apply " + section, key=f"apply-{section}"):
            try:
                if editor.pending:
                    raise ValueError("Apply or discard stage edits first")
                data = config.model_dump(mode="json")
                data[section] = settings
                editor.draft = PipelineConfig.model_validate(data)
                st.session_state[f"pending_{section}"] = False
                st.rerun()
            except ValueError as error:
                fail(error)


def show_preview(bundle=None, prefix="preview") -> None:
    bundle = bundle if bundle is not None else st.session_state.get("preview")
    if bundle is None:
        return
    original, baseline, result, config_hash, source_id = bundle
    editor = st.session_state.get("editor")
    if (
        prefix == "preview"
        and editor
        and (editor.draft.identity() != config_hash or editor.pending)
    ):
        st.warning("Preview is stale. Apply your edits and preview again.")
    realization = (
        "baseline" if result.metadata["baseline"] else f"variant {result.metadata['variant']}"
    )
    st.caption(
        f"Source {source_id} · Configuration {config_hash[:12]} · {realization} · segment {result.metadata['segment']}"
    )
    st.caption(
        "Processed waveform is the signal before feature extraction; SpecAugment has no reconstructed waveform."
    )
    channel = st.selectbox(
        "Preview channel", range(result.waveform.samples.shape[0]), key=prefix + "_channel"
    )
    left, right = st.columns(2)
    left.plotly_chart(
        waveform_figure(
            original.samples,
            original.sample_rate,
            "Decoded original",
            min(channel, original.samples.shape[0] - 1),
        ),
        width="stretch",
    )
    right.plotly_chart(
        waveform_figure(
            result.waveform.samples, result.waveform.sample_rate, "Processed waveform", channel
        ),
        width="stretch",
    )
    peak = float(np.abs(result.waveform.samples).max())
    playback = result.waveform.samples / max(1.0, peak)
    st.caption(f"Playback only: gain {1 / max(1.0, peak):.6g}. Exported values are unchanged.")
    st.audio(
        playback if playback.shape[0] <= 2 else playback[channel],
        sample_rate=result.waveform.sample_rate,
    )
    st.plotly_chart(
        waveform_figure(
            baseline.waveform.samples,
            baseline.waveform.sample_rate,
            "Preprocessed baseline waveform",
            channel,
        ),
        width="stretch",
    )
    try:
        settings = Features.model_validate(result.features.metadata["settings"])
        original_feature = extract(original, settings, 16_000_000)
        st.plotly_chart(
            feature_figure(
                original_feature.values,
                original_feature.metadata,
                "Decoded original spectrogram",
                min(channel, original.samples.shape[0] - 1),
            ),
            width="stretch",
        )
    except ValueError as error:
        st.info(
            f"Original spectrogram cannot use these feature settings at its original sample rate: {error}"
        )
    limits = (
        float(min(baseline.features.values.min(), result.features.values.min())),
        float(max(baseline.features.values.max(), result.features.values.max())),
    )
    left.plotly_chart(
        feature_figure(
            baseline.features.values,
            baseline.features.metadata,
            "Unaugmented baseline features",
            channel,
            limits,
        ),
        width="stretch",
    )
    right.plotly_chart(
        feature_figure(
            result.features.values, result.features.metadata, "Augmented features", channel, limits
        ),
        width="stretch",
    )
    stage_name = st.selectbox(
        "Inspect intermediate stage", list(result.intermediates), key=prefix + "_stage"
    )
    array = result.intermediates[stage_name]
    st.json(statistics(array))
    st.caption("Numerical slice (full-resolution values, first 100 positions)")
    st.dataframe(array[0, :, :100] if array.ndim == 3 else array[:, :100])
    with st.expander("Realized parameters and metadata"):
        st.json(result.metadata)


def workspace_screen() -> None:
    editor = st.session_state.get("editor")
    if editor is None:
        st.info("Create or select a pipeline first.")
        return
    st.title("Shape your signal")
    st.caption("03 / PIPELINE WORKSPACE · Select to edit. Enable separately. Save deliberately.")
    left, center, right = st.columns([1, 1.3, 1.6], gap="large")
    with left:
        name = st.text_input(
            "Pipeline name", value=editor.draft.name, key=f"name-{st.session_state.epoch}"
        )
        description = st.text_area(
            "Description",
            value=editor.draft.description,
            key=f"description-{st.session_state.epoch}",
        )
        seed = st.text_input(
            "Root random seed",
            value=str(editor.draft.seed),
            key=f"seed-{st.session_state.epoch}",
        )
        try:
            data = editor.draft.model_dump(mode="json")
            data.update(name=name, description=description, seed=int(seed))
            editor.draft = PipelineConfig.model_validate(data)
            st.session_state.workspace_invalid = False
        except ValueError as error:
            st.session_state.workspace_invalid = True
            fail(error)
        st.markdown("**Processing order**")
        for stage in editor.draft.stages:
            st.write(("🟢 " if stage.enabled else "⚪ ") + NAMES[stage.kind])
        target = st.selectbox(
            "Stage to move", [s.kind for s in editor.draft.stages], format_func=lambda k: NAMES[k]
        )
        up, down = st.columns(2)
        movement = -1 if up.button("↑ Up") else 1 if down.button("↓ Down") else 0
        if movement:
            try:
                if editor.pending:
                    raise ValueError("Save/discard unapplied edits before reordering")
                data = editor.draft.model_dump(mode="json")
                index = next(i for i, s in enumerate(data["stages"]) if s["kind"] == target)
                new = index + movement
                if not 0 <= new < len(data["stages"]):
                    raise ValueError("Stage is already at the boundary")
                data["stages"][index], data["stages"][new] = (
                    data["stages"][new],
                    data["stages"][index],
                )
                editor.draft = PipelineConfig.model_validate(data)
                st.rerun()
            except ValueError as error:
                fail(error)
        configuration_form(editor, "preprocessing")
        configuration_form(editor, "output")
        if st.button("Discard current draft…"):
            open_dialog("discard")
    with right:
        stage_editor(editor)
    with center:
        st.subheader("Augmentation toolbox")
        st.caption("Green = enabled · grey = disabled · outlined = selected")
        for stage in editor.draft.stages:
            key = f"technique_{stage.kind}"
            color = "#183d32" if stage.enabled else "#202734"
            border = "#edb95e" if editor.selected == stage.kind else "#344051"
            st.markdown(
                f"<style>.st-key-{key} button {{background:{color};border:2px solid {border};}}</style>",
                unsafe_allow_html=True,
            )
            if st.button(NAMES[stage.kind], key=key, width="stretch"):
                try:
                    if pending_settings():
                        raise ValueError(
                            "Apply or discard preprocessing/output edits before switching stages"
                        )
                    editor.select(stage.kind)
                    bump()
                    st.rerun()
                except ValueError as error:
                    fail(error)
        st.divider()
        st.caption("Waveform → feature extraction → feature masking")
        st.write("All previews and dataset exports use the same numerical pipeline.")
        if st.button(
            "Save pipeline…",
            key="save_pipeline",
            type="primary" if editor.dirty else "secondary",
            disabled=not editor.dirty or editor.pending or pending_settings(),
            width="stretch",
        ):
            open_dialog("save", editor.confirmation())
        st.caption(
            "Unapplied stage edits"
            if editor.pending
            else "Unsaved pipeline"
            if editor.dirty
            else "Saved to library"
        )
        st.download_button(
            "Export current draft JSON",
            editor.draft.model_dump_json(indent=2),
            "pipeline.json",
            "application/json",
            disabled=editor.pending,
            width="stretch",
        )
        if st.button(
            "Run pipeline →",
            type="primary",
            disabled=editor.pending or pending_settings() or not selected_records(),
            width="stretch",
        ):
            jump(3)
    st.divider()
    st.subheader("Listen to the numbers")
    if selected_records():
        item = st.selectbox(
            "Preview source", selected_records(), format_func=lambda r: Path(r.path).name
        )
        if st.button(
            "Generate preview",
            disabled=editor.pending or pending_settings(),
            key="generate_preview",
        ):
            try:
                with st.spinner("Processing the selected source…"):
                    if content_hash(Path(item.path)) != item.content_hash:
                        raise ValueError(
                            "Source changed since validation; re-import it before previewing"
                        )
                    original, _ = decode(Path(item.path), item.track, editor.draft.max_samples)
                    base, _ = preprocess(
                        original, editor.draft.preprocessing, editor.draft.max_samples
                    )
                    segment_id, part = next(segments(base, editor.draft.output, item.transcript))
                    baseline = execute(
                        part,
                        editor.draft,
                        item.source_id,
                        segment=segment_id,
                        baseline=True,
                        preprocessed=True,
                    )
                    result = execute(
                        part,
                        editor.draft,
                        item.source_id,
                        segment=segment_id,
                        retain=True,
                        preprocessed=True,
                    )
                    st.session_state.preview = (
                        original,
                        baseline,
                        result,
                        editor.draft.identity(),
                        item.source_id,
                    )
            except Exception as error:
                fail(error)
    show_preview()


@st.dialog("Confirm processing run", width="large", dismissible=False)
def run_dialog(token: str, destination: str) -> None:
    editor = st.session_state.editor
    try:
        config = editor.snapshot(token)
        request = prepare_request(config, selected_records())
        st.write(
            f"{len(request.records)} eligible sources · {config.name} · {config.output.format}"
        )
        st.code(destination)
        st.json(
            {
                "splits": request.splits,
                "output": config.output.model_dump(mode="json"),
                "seed": config.seed,
            }
        )
        if editor.dirty:
            st.warning(
                "This run uses the reviewed unsaved draft. It will not overwrite the saved pipeline."
            )
        if st.button("Confirm and start processing", type="primary", key="confirm_run"):
            running = st.session_state.get("job")
            if running and status(Path(running))["state"] in ("running", "pending"):
                raise ValueError(
                    "A job is already active. Cancel it or wait before starting another."
                )
            job = submit(Path(destination).expanduser(), request)
            st.session_state.job = str(job)
            st.session_state.pop("confirmation_dialog", None)
            st.session_state.pop("output_destination", None)
            jump(4)
    except Exception as error:
        fail(error)
    if st.button("Cancel run confirmation"):
        close_dialog()


def review_screen() -> None:
    editor = st.session_state.get("editor")
    if editor is None:
        st.info("Choose a pipeline first.")
        return
    st.title("One final look")
    st.caption("04 / REVIEW & RUN · Confirm an immutable snapshot before processing.")
    if editor.pending:
        st.error("Unapplied augmentation edits: return to Workspace to save or discard them.")
    elif editor.dirty:
        st.warning(
            "This pipeline has unsaved changes. Save it in Workspace, or explicitly run this draft below."
        )
    config = editor.draft
    a, b, c = st.columns(3)
    a.metric("Eligible files", len(selected_records()))
    b.metric("Variants / training source", config.output.variants)
    c.metric("Export format", config.output.format.upper())
    st.subheader(config.name)
    st.write(" → ".join(NAMES[s.kind] for s in config.stages if s.enabled))
    st.dataframe(
        [
            {
                "source": Path(r.path).name,
                "group": r.group_id,
                "supplied_split": r.split,
                "track": r.track,
            }
            for r in selected_records()
        ],
        hide_index=True,
    )
    configuration_form(editor, "output")
    with st.expander("Review all parameter values and randomization", expanded=False):
        st.json(config.model_dump(mode="json"))
    default = str(
        DATA / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    )
    st.session_state.setdefault("output_destination", default)
    destination = st.text_input("New output directory (must not exist)", key="output_destination")
    ready = False
    try:
        request = prepare_request(config, selected_records())
        counts = {
            split: list(request.splits.values()).count(split)
            for split in ("train", "validation", "test")
        }
        st.info("Achieved source splits: " + " · ".join(f"{k}: {v}" for k, v in counts.items()))
        ready = True
    except Exception as error:
        fail(error)
    if st.button(
        "Review and confirm run…",
        key="review_run",
        type="primary",
        disabled=not ready or editor.pending or pending_settings(),
    ):
        open_dialog("run", editor.confirmation(), destination)


@st.fragment(run_every="2s")
def progress_view(job: Path) -> None:
    current = status(job)
    st.subheader(current["state"].replace("_", " ").title())
    done = current.get("completed_sources", 0) + current.get("failed_sources", 0)
    total = current.get("total_sources", 1)
    st.progress(min(done / max(total, 1), 1), text=f"{done} / {total} sources")
    a, b, c = st.columns(3)
    a.metric("Completed sources", current.get("completed_sources", 0))
    b.metric("Failed sources", current.get("failed_sources", 0))
    c.metric("Exported tensors", current.get("successful_items", 0))
    if current.get("current"):
        st.caption("Current source: " + current["current"])
    if current.get("error"):
        st.error(current["error"])
    if current["state"] in ("pending", "running"):
        if st.button("Cancel after current item", key="cancel_job"):
            cancel(job)
            st.info("Cancellation requested. Completed artifacts will be retained.")
    else:
        st.caption("Run finalized. Refresh results to inspect all successful items.")


def results_screen() -> None:
    st.title("Explore your results")
    st.caption("05 / RESULTS · Real tensors, complete provenance, portable exports.")
    if "job" not in st.session_state:
        st.info("Run a confirmed pipeline to see results, or open an existing run directory.")
    existing = st.text_input("Open an existing run directory", key="existing_run")
    if st.button("Open run", disabled=not existing):
        candidate = Path(existing).expanduser().resolve()
        if (candidate / "status.json").is_file():
            st.session_state.job = str(candidate)
        else:
            st.error("No job status found in that directory")
    if "job" not in st.session_state:
        return
    job = Path(st.session_state.job)
    st.code(str(job))
    progress_view(job)
    st.button("Refresh results")
    for name in (
        "config.json",
        "environment.json",
        "manifest.jsonl",
        "errors.jsonl",
        "report.json",
    ):
        path = job / name
        if path.exists():
            st.download_button("Download " + name, path.read_bytes(), name, key="download-" + name)
    errors = job / "errors.jsonl"
    if errors.exists():
        with st.expander("Processing errors", expanded=True):
            st.code(errors.read_text())
    manifest = job / "manifest.jsonl"
    entries = []
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                st.warning("Manifest tail is still being written; refresh shortly.")
    if not entries:
        return
    index = st.selectbox(
        "Exported item",
        range(len(entries)),
        format_func=lambda i: (
            f"{entries[i]['source']['source_id']} · {entries[i]['split']} · segment {entries[i]['segment']} · variant {entries[i]['variant']}"
        ),
    )
    entry = entries[index]
    try:
        path = (job / entry["artifact"]).resolve()
        if not path.is_relative_to(job.resolve()):
            raise ValueError("Manifest artifact escapes the run directory")
        array = load_tensor(path)
        st.json(statistics(array))
        channel = st.selectbox("Tensor channel", range(array.shape[0]), key="result_channel")
        if array.ndim == 2:
            st.plotly_chart(
                waveform_figure(
                    array, entry["processing"]["sample_rate"], "Exported waveform", channel
                ),
                width="stretch",
            )
        else:
            valid = entry["lengths"]["valid_length"]
            st.plotly_chart(
                feature_figure(
                    array[..., :valid],
                    entry["processing"]["features"],
                    "Exported features (valid frames)",
                    channel,
                ),
                width="stretch",
            )
        st.caption("Exact numerical slice · first 100 positions")
        st.dataframe(array[channel, :, :100] if array.ndim == 3 else array[:, :100])
        st.download_button("Download tensor", path.read_bytes(), path.name)
        with st.expander("Full item metadata"):
            st.json(entry)
        if st.button("Recompute original and intermediate comparisons"):
            config = PipelineConfig.model_validate_json((job / "config.json").read_text())
            source = entry["source"]
            if content_hash(Path(source["path"])) != source["content_hash"]:
                raise ValueError(
                    "Source changed or moved; comparison cannot reproduce the exported context"
                )
            request = json.loads((job / "request.json").read_text())
            for rir_path, digest in request["rir_hashes"].items():
                if content_hash(Path(rir_path)) != digest:
                    raise ValueError("RIR has changed since export")
            original, _ = decode(Path(source["path"]), source["track"], config.max_samples)
            base, _ = preprocess(original, config.preprocessing, config.max_samples)
            segment_audio = next(
                a
                for i, a in segments(base, config.output, source["transcript"])
                if i == entry["segment"]
            )
            baseline = execute(
                segment_audio,
                config,
                source["source_id"],
                max(entry["variant"], 0),
                entry["segment"],
                baseline=True,
                preprocessed=True,
            )
            result = execute(
                segment_audio,
                config,
                source["source_id"],
                max(entry["variant"], 0),
                entry["segment"],
                baseline=entry["variant"] == -1,
                retain=True,
                preprocessed=True,
            )
            st.session_state.result_comparison = (
                entry["artifact"],
                (original, baseline, result, config.identity(), source["source_id"]),
            )
        comparison = st.session_state.get("result_comparison")
        if comparison and comparison[0] == entry["artifact"]:
            st.caption(
                "Recomputed intermediates before output padding/cropping. Original is the full decoded source."
            )
            show_preview(comparison[1], prefix="result_compare")
    except Exception as error:
        fail(error)


def main() -> None:
    global DATA
    DATA = Path(
        os.environ.get("WAVEFORGE_DATA", str(Path.cwd() / ".cache" / "waveforge"))
    ).resolve()
    st.set_page_config(page_title="WaveForge · Guided", page_icon="〰️", layout="wide")
    st.markdown(
        """<style>
    .block-container {max-width:1500px;padding-top:4rem;} h1 {letter-spacing:-.035em;}
    [data-testid="stMetric"] {background:#161e2c;padding:1rem;border-radius:12px;}
    button[kind="primary"] {color:#111827;} [data-testid="stCaptionContainer"] {color:#94a3b8;}
    </style>""",
        unsafe_allow_html=True,
    )
    st.session_state.setdefault("screen", 0)
    st.session_state.setdefault("epoch", 0)
    st.markdown(
        "**〰 WAVEFORGE** &nbsp; / &nbsp; GUIDED RESEARCH WORKBENCH", unsafe_allow_html=True
    )
    columns = st.columns(5)
    for i, label in enumerate(SCREENS):
        disabled = (i in (1, 3) and not selected_records()) or (
            i in (2, 3) and st.session_state.get("editor") is None
        )
        if columns[i].button(
            f"{i + 1:02}  {label}",
            key=f"nav-{i}",
            type="primary" if st.session_state.screen == i else "secondary",
            disabled=disabled,
            width="stretch",
        ):
            if pending_settings() and i != st.session_state.screen:
                st.error(
                    "Apply or discard the visible preprocessing/output edits before navigating."
                )
            else:
                jump(i)
    st.progress((st.session_state.screen + 1) / 5)
    [data_screen, library_screen, workspace_screen, review_screen, results_screen][
        st.session_state.screen
    ]()
    dialog = st.session_state.get("confirmation_dialog")
    if dialog:
        kind, arguments = dialog
        handlers: dict[str, Callable[..., None]] = {
            "save": save_dialog,
            "delete": delete_dialog,
            "discard": discard_dialog,
            "run": run_dialog,
        }
        handlers[kind](*arguments)
