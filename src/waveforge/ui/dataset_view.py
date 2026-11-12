"""Dataset controls submit immutable jobs and poll disk state across reruns."""

import json
from pathlib import Path

import streamlit as st

from waveforge.config import PipelineConfig
from waveforge.datasets import assign_splits, import_directory, import_manifest, import_paths
from waveforge.datasets.jobs import JobOptions, cancel, prepare_job, read_status, submit
from waveforge.datasets.lengths import LengthPolicy


@st.fragment(run_every="2s")
def job_monitor() -> None:
    if "job_root" not in st.session_state:
        return
    root = Path(st.session_state.job_root)
    try:
        status = read_status(root)
    except (OSError, ValueError) as exc:
        st.error(f"Cannot read job: {exc}")
        return
    st.markdown(f"**Job: {status['state']}**")
    st.caption(f"Output directory: {root}")
    columns = st.columns(4)
    for col, key in zip(columns, ["pending", "running", "completed", "failed"], strict=True):
        col.metric(f"Sources {key}", status[key])
    st.write(f"Exported items: {status['items_completed']}; failed items: {status['items_failed']}")
    st.progress(
        min(1.0, (status["completed"] + status["failed"]) / max(1, status["sources_total"]))
    )
    if status["state"] in {"pending", "running"} and st.button("Cancel at next item boundary"):
        cancel(root)
        st.info("Cancellation requested; the current item may finish first.")
    st.json(status, expanded=False)
    errors = root / "errors.jsonl"
    if errors.exists():
        st.download_button(
            "Download item errors", errors.read_bytes(), "errors.jsonl", key="job-errors"
        )
        # Only retain the last 20 lines in UI memory.
        from collections import deque

        with errors.open() as stream:
            for line in deque(stream, maxlen=20):
                st.error(json.loads(line).get("error", line))
    if (root / "report.json").exists():
        st.download_button(
            "Download completion report", (root / "report.json").read_bytes(), "report.json"
        )


def dataset_view(config: PipelineConfig | None) -> None:
    st.subheader("Build a tensor dataset")
    st.caption(
        "Splits are assigned before segmentation and augmentation. CSV labels are strings; "
        "JSONL labels may be structured. Only untimed transcripts are supported."
    )
    mode = st.radio("Dataset source", ["Local directory", "CSV/JSONL manifest", "Imported uploads"])
    source = st.text_input("Directory or manifest path", key="dataset-path")
    if st.button("Validate dataset inputs"):
        try:
            if mode == "Local directory":
                records = import_directory(source)
            elif mode == "CSV/JSONL manifest":
                records = import_manifest(source)
            else:
                records = import_paths(st.session_state.get("upload_paths", []))
            st.session_state.dataset_records = records
            st.session_state.dataset_signature = (
                mode,
                source,
                tuple(st.session_state.get("upload_paths", [])),
            )
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    records = st.session_state.get("dataset_records", [])
    stale = st.session_state.get("dataset_signature") != (
        mode,
        source,
        tuple(st.session_state.get("upload_paths", [])),
    )
    if records:
        st.write(
            f"Validated sources: {len(records)} · "
            f"unique file contents: {len({r.content_sha256 for r in records})}"
        )
        st.dataframe(
            [
                {
                    "path": r.path,
                    "source_id": r.source_id,
                    "group": r.group_id,
                    "split": r.split,
                    "transcript": r.transcript,
                }
                for r in records[:100]
            ],
            hide_index=True,
        )
        if stale:
            st.warning("Dataset source changed; validate again before submitting.")
    c1, c2, c3 = st.columns(3)
    ratios = (
        float(c1.number_input("Train fraction", value=0.8)),
        float(c2.number_input("Validation fraction", value=0.1)),
        float(c3.number_input("Test fraction", value=0.1)),
    )
    split_seed = int(st.number_input("Split seed", min_value=0, value=0))
    if st.button("Check split allocation", disabled=not records):
        try:
            assigned = assign_splits(records, ratios, split_seed)
            st.json(
                {s: sum(r.split == s for r in assigned) for s in ("train", "validation", "test")}
            )
        except ValueError as exc:
            st.error(str(exc))
    variants = int(st.number_input("Augmented variants per eligible source", min_value=0, value=1))
    baseline = st.checkbox("Include augmentation-free baseline", value=True)
    training_only = st.checkbox("Augment training split only", value=True)
    st.caption(
        "Probability gates and identity settings can produce unchanged variants; "
        "distinctness is not guaranteed."
    )
    output = st.selectbox("Tensor outputs", ["features", "waveform", "both"])
    format_name = st.selectbox("Tensor format", ["npz", "npy", "pt"])
    length_mode = st.selectbox("Output length policy", ["variable", "pad", "crop"])
    length = int(
        st.number_input(
            "Output length (samples for waveform; frames for features)", min_value=0, value=0
        )
    )
    segment = int(
        st.number_input(
            "Pre-augmentation segment samples (0 = whole recording)", min_value=0, value=0
        )
    )
    max_file = int(st.number_input("Maximum encoded file size (MiB)", min_value=1, value=1024))
    destination = st.text_input(
        "New output directory (must not already exist)", key="dataset-destination"
    )
    if st.button(
        "Start dataset job",
        type="primary",
        disabled=not records or stale or config is None or not destination,
    ):
        try:
            assert config is not None
            options = JobOptions(
                variants,
                baseline,
                training_only,
                format_name,
                output,
                LengthPolicy(length_mode, length, segment),
                max_file * 1048576,
            )
            if "job_root" in st.session_state and read_status(Path(st.session_state.job_root))[
                "state"
            ] in {"pending", "running"}:
                raise ValueError("The previous job is active; finish or cancel it first")
            root = prepare_job(
                destination, records, config, options, ratios=ratios, split_seed=split_seed
            )
            st.session_state.job_root = str(root)
            submit(root)
            st.success("Job submitted. Configuration changes now affect only future jobs.")
        except (OSError, ValueError) as exc:
            st.error(f"Submission failed: {exc}")
    recovery = st.text_input("Inspect an existing job directory", key="job-recovery")
    if st.button("Attach job monitor") and recovery:
        try:
            read_status(Path(recovery))
            st.session_state.job_root = recovery
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    job_monitor()
