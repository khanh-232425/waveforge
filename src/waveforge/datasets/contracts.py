from dataclasses import dataclass
from typing import Any, Protocol

from waveforge.contracts import FloatArray


@dataclass
class ExportRecord:
    sample_id: str
    split: str
    arrays: dict[str, FloatArray]
    metadata: dict[str, Any]


class Writer(Protocol):
    def write(self, record: ExportRecord) -> dict[str, Any]:
        """Publish all tensors before reporting successful portable artifact references."""
        ...
