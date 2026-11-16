"""Publish numerical artifacts first, then append durable successful manifest rows."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from waveforge.audio import FloatArray, checked


def export_tensor(path: Path, array: FloatArray, format: str) -> None:
    checked(array, array.ndim)
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tensor-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            if format == "npy":
                np.save(file, array, allow_pickle=False)
            elif format == "npz":
                np.savez_compressed(file, tensor=array)
            elif format == "pt":
                try:
                    import torch
                except ImportError:
                    raise ValueError("PyTorch export requires: uv sync --extra torch") from None
                torch.save(torch.from_numpy(array.copy()), file)
            else:
                raise ValueError("Unknown tensor format")
            file.flush()
            os.fsync(file.fileno())
        # Hard-link publication is atomic and fails if destination already exists.
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def append_json(path: Path, entry: dict) -> None:
    with path.open("a") as file:
        file.write(json.dumps(entry, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def load_tensor(path: Path) -> FloatArray:
    if path.suffix == ".pt":
        import torch

        result = torch.load(path, map_location="cpu", weights_only=True).numpy()
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            result = archive["tensor"]
    else:
        result = np.load(path, allow_pickle=False)
    return checked(result, result.ndim)
