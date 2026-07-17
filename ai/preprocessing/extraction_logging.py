"""Structured file logging for dataset extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import traceback


@dataclass(frozen=True)
class FailureRecord:
    video_id: str
    gloss: str
    full_path: str
    exception_type: str
    traceback: str
    reason: str
    timestamp: str


class ExtractionLogger:
    """Writes a readable log and a machine-readable failure manifest."""

    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self.failure_path = log_dir / "failed_videos.json"
        self.failures: list[FailureRecord] = []
        self.logger = logging.getLogger("dataset_extraction")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logger.handlers.clear()
        handler = logging.FileHandler(log_dir / "extraction.log", mode="w", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(handler)
        self._flush_failures()

    def record_failure(self, video_id: str, gloss: str, path: Path, error: BaseException, reason: str) -> FailureRecord:
        record = FailureRecord(
            video_id=video_id,
            gloss=gloss,
            full_path=str(path.resolve()),
            exception_type=type(error).__name__,
            traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)),
            reason=reason,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.failures.append(record)
        self.logger.error("video_id=%s gloss=%s reason=%s path=%s", video_id, gloss, reason, path)
        self._flush_failures()
        return record

    def warning(self, video_id: str, gloss: str, message: str) -> None:
        self.logger.warning("video_id=%s gloss=%s %s", video_id, gloss, message)

    def success(self, video_id: str, gloss: str, elapsed: float) -> None:
        self.logger.info("video_id=%s gloss=%s status=processed elapsed_seconds=%.4f", video_id, gloss, elapsed)

    def _flush_failures(self) -> None:
        temporary = self.failure_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps([asdict(item) for item in self.failures], indent=2), encoding="utf-8")
        temporary.replace(self.failure_path)
