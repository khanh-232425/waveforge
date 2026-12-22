"""Atomic JSON persistence and safe, opaque pipeline identifiers."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

from waveforge.config import PipelineConfig


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(value, file, indent=2, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class PipelineStore:
    def __init__(self, directory: Path):
        self.directory = directory

    def path(self, identifier: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("Invalid pipeline identifier")
        return self.directory / f"{identifier}.json"

    def load(self, identifier: str) -> PipelineConfig:
        return PipelineConfig.model_validate_json(self.path(identifier).read_text())

    def save(
        self,
        config: PipelineConfig,
        identifier: str | None = None,
        expected_hash: str | None = None,
    ) -> str:
        config = PipelineConfig.model_validate_json(config.model_dump_json())
        identifier = identifier or uuid.uuid4().hex
        path = self.path(identifier)
        if path.exists() and (
            expected_hash is None or self.load(identifier).identity() != expected_hash
        ):
            raise ValueError("Saved pipeline changed on disk; reload or duplicate before saving")
        atomic_json(path, config.model_dump(mode="json"))
        return identifier

    def delete(self, identifier: str, expected_hash: str) -> None:
        if self.load(identifier).identity() != expected_hash:
            raise ValueError("Pipeline changed on disk; reload before deleting")
        self.path(identifier).unlink()

    def listing(self) -> list[tuple[str, PipelineConfig | None, str | None]]:
        items: list[tuple[str, PipelineConfig | None, str | None]] = []
        for path in sorted(
            self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            try:
                items.append((path.stem, self.load(path.stem), None))
            except (ValueError, OSError) as error:
                items.append((path.stem, None, str(error)))
        return items
