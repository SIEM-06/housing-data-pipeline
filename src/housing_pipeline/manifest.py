"""Per-run manifest: what each step read, wrote, dropped and how long it took.

The manifest is the pipeline's audit trail. Every stage records its steps into a
:class:`RunManifest`; the CLI writes it to ``lake/_manifests/<run_id>.json`` and
copies the latest one to ``reports/run_manifest.json``.
"""

from __future__ import annotations

import json
import platform
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class StepRecord:
    """One transformation step inside a stage."""

    stage: str
    step: str
    rows_in: int | None = None
    rows_out: int | None = None
    dropped: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def rows_dropped(self) -> int | None:
        if self.rows_in is None or self.rows_out is None:
            return None
        return self.rows_in - self.rows_out


@dataclass
class RunManifest:
    """Collects step records for one invocation of the pipeline."""

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    finished_at: str | None = None
    stages: list[str] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.environment:
            self.environment = {"python": platform.python_version(), "platform": platform.system()}

    @contextmanager
    def step(self, stage: str, step: str, *, rows_in: int | None = None) -> Iterator[StepRecord]:
        """Time a step; the caller fills ``rows_out`` / ``dropped`` on the yielded record."""
        record = StepRecord(stage=stage, step=step, rows_in=rows_in)
        started = time.perf_counter()
        try:
            yield record
        finally:
            record.seconds = round(time.perf_counter() - started, 4)
            self.steps.append(record)

    def add_output(self, name: str, path: Path, rows: int, *, root: Path | None = None) -> None:
        """Register a written dataset (path stored relative to the project root)."""
        shown = path
        if root is not None:
            try:
                shown = path.relative_to(root)
            except ValueError:
                shown = path
        self.outputs[name] = {"path": shown.as_posix(), "rows": int(rows)}

    def finish(self) -> None:
        self.finished_at = datetime.now(UTC).isoformat(timespec="seconds")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for raw, record in zip(payload["steps"], self.steps, strict=True):
            raw["rows_dropped"] = record.rows_dropped
        payload["total_seconds"] = round(sum(s.seconds for s in self.steps), 4)
        return payload

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str) + "\n", encoding="utf-8")
        return path
