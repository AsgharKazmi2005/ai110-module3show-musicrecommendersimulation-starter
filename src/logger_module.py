"""
logger_module.py
Structured JSON logging and per-session interaction tracking for VibeAI.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def setup_logger(session_id: Optional[str] = None) -> logging.Logger:
    """Set up dual-output logging: JSON file + minimal console."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"session_{session_id}.log"

    logger = logging.getLogger("vibeai")
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

    if not logger.handlers:
        console = logging.StreamHandler()
        console.setLevel(logging.WARNING)
        console.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(_JsonFormatter())

        logger.addHandler(console)
        logger.addHandler(file_handler)

    return logger


class _JsonFormatter(logging.Formatter):
    """Emit each log record as a single JSON line for easy parsing."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "data"):
            payload["data"] = record.data
        return json.dumps(payload)


class InteractionLogger:
    """
    Tracks every agent interaction within a session.
    Writes structured records to the logger and exposes a summary.
    """

    def __init__(self, logger: logging.Logger):
        self._logger = logger
        self._interactions: List[Dict] = []

    def log_interaction(self, user_input: str, agent_output: Dict) -> None:
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "user_input": user_input[:200],
            "songs_returned": len(agent_output.get("songs", [])),
            "detected_mood": agent_output.get("detected_mood"),
            "feature_used": agent_output.get("feature_used"),
            "quality_score": agent_output.get("quality_score"),
            "is_journey": agent_output.get("is_journey", False),
            "success": agent_output.get("success", True),
        }
        self._interactions.append(entry)
        self._emit(logging.INFO, "interaction_logged", entry)

    def log_error(self, error: Exception, context: str = "") -> None:
        self._emit(
            logging.ERROR,
            f"Error in {context}: {error}",
            {"error_type": type(error).__name__, "context": context, "detail": str(error)},
        )

    def log_guardrail_block(self, user_input: str, reason: str) -> None:
        self._emit(
            logging.WARNING,
            "guardrail_blocked",
            {"user_input": user_input[:100], "reason": reason},
        )

    def get_session_summary(self) -> Dict:
        total = len(self._interactions)
        if total == 0:
            return {"total_interactions": 0, "successful": 0, "failed": 0}

        successful = sum(1 for i in self._interactions if i.get("success"))
        scores = [i["quality_score"] for i in self._interactions if isinstance(i.get("quality_score"), int)]
        return {
            "total_interactions": total,
            "successful": successful,
            "failed": total - successful,
            "avg_songs_per_response": round(
                sum(i["songs_returned"] for i in self._interactions) / total, 1
            ),
            "avg_quality_score": round(sum(scores) / len(scores), 1) if scores else "N/A",
            "moods_detected": [i["detected_mood"] for i in self._interactions if i.get("detected_mood")],
            "journey_requests": sum(1 for i in self._interactions if i.get("is_journey")),
        }

    def _emit(self, level: int, message: str, data: Dict) -> None:
        record = self._logger.makeRecord(
            "vibeai", level, "", 0, message, (), None
        )
        record.data = data
        self._logger.handle(record)
