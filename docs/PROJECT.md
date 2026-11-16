# Project description

## Overview

WaveForge is a research-oriented audio preparation application that transforms
recordings into reproducible numerical datasets. It combines a guided interface
with a UI-independent Python processing engine, letting users inspect what each
stage does before applying the same pipeline to a dataset.

The project serves audio and speech researchers, students learning signal
processing, and practitioners preparing machine-learning inputs. It focuses on
data preparation and inspection, not neural-network training or ASR inference.

## From recordings to tensors

Users select audio or video files, review decoding eligibility, and choose or build
a reusable JSON pipeline. The workspace exposes preprocessing, feature extraction,
and six augmentation techniques. Each technique can be selected for editing
independently of whether it is enabled. Unapplied edits, pipeline drafts, saved
configurations, and confirmed runs have separate state.

A confirmed run uses immutable settings and processes sources incrementally.
Results include actual waveforms and feature tensors, shape/dtype/statistics,
intermediate outputs, realized augmentation settings, and portable manifests.
The same numerical core serves previews and batch exports.

## Research and data-integrity principles

- Preserve channel axes and explicit numerical representations.
- Make sampling rates, windows, logarithms, floors, and length policies inspectable.
- Use isolated seeded generators; record gates, rates, masks, fades, and RIR identity.
- Split source groups and exact duplicates before producing derivatives.
- Publish tensors before recording successful manifest rows; never silently overwrite runs.
- Preserve annotations and reject unsupported time-alignment transformations.

FadeOutIn follows the repository's research contract: 16 intervals, ratio 0.02,
and probability 1 when enabled, with linear fades to zero and multiplicative
overlaps. Published constructor defaults of 4/0.03 are distinguished explicitly.
No ASR accuracy improvement or bitwise equivalence claim is made.

## Technical scope

Python 3.12 powers a Streamlit frontend, NumPy/SciPy/librosa processing, SoundFile
and FFmpeg decoding, Plotly inspection, and validated Pydantic configuration.
PyTorch is optional and scoped to tensor serialization. No database server,
queue broker, GPU processing stack, or hosted API is required.

Branch `waveforge_v1` packages the independent guided implementation, originally
built from documentation foundation `2cceec1`. It does not extend or merge the
original Codex or Argon implementations. The branch name is a publication label;
package metadata remains version 0.1.0 and configuration schema remains version 1.

The supported deployment model is a local workstation or private single-user
remote machine. Public multi-user hosting, durable job resume, model training,
time-aligned transcript transformation, and bundled RIR assets are outside scope.

See [deployment guidance](DEPLOYMENT.md), [architecture](ARCHITECTURE.md),
[verification evidence](VERIFICATION.md), and [the roadmap](../TASKS.md).
