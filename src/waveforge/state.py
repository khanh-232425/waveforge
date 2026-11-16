"""UI-independent transitions for unapplied edits, drafts, and confirmations."""

from dataclasses import dataclass, field
from typing import Any

from pydantic import TypeAdapter

from waveforge.config import PipelineConfig, Stage, replace_stage
from waveforge.persistence import PipelineStore


@dataclass
class Editor:
    draft: PipelineConfig = field(default_factory=PipelineConfig)
    saved: PipelineConfig | None = None
    identifier: str | None = None
    selected: str = "speed"
    edits: dict[str, Any] | None = None

    @property
    def pending(self) -> bool:
        original = next(s for s in self.draft.stages if s.kind == self.selected)
        return self.edits is not None and self.edits != original.model_dump(mode="json")

    @property
    def dirty(self) -> bool:
        return self.saved is None or self.draft.canonical() != self.saved.canonical()

    def select(self, kind: str) -> None:
        if self.pending:
            raise ValueError("Save or explicitly discard unapplied stage edits before switching")
        self.selected, self.edits = kind, None

    def apply(self) -> None:
        if self.edits is not None:
            stage = TypeAdapter(Stage).validate_python(self.edits)
            self.draft = replace_stage(self.draft, stage)
            self.edits = None

    def confirmation(self) -> str:
        if self.pending:
            raise ValueError("Save or discard unapplied augmentation edits first")
        return self.draft.identity()

    def save(self, store: PipelineStore, token: str) -> None:
        if token != self.confirmation():
            raise ValueError("Draft changed after confirmation; review again")
        self.identifier = store.save(
            self.draft, self.identifier, self.saved.identity() if self.saved else None
        )
        self.saved = self.draft

    def snapshot(self, token: str) -> PipelineConfig:
        if token != self.confirmation():
            raise ValueError("Draft changed after review; confirm again")
        return PipelineConfig.model_validate_json(self.draft.model_dump_json())
