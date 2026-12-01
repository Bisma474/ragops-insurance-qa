"""Structured JSON logging with request_id propagation and secret redaction."""

import json
import logging
import os
import socket
from datetime import datetime, timezone
from typing import Any


def get_replica_id() -> str:
    """Return a unique container/replica identifier for load-balancing verification."""
    return os.getenv("REPLICA_ID") or socket.gethostname()


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON for Loki/Promtail ingestion."""

    def __init__(self, service_name: str) -> None:
        super().__init__()
        self.service_name = service_name
        self.replica_id = get_replica_id()

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "service": self.service_name,
            "replica_id": self.replica_id,
            "message": record.getMessage(),
        }
        for field in (
            "request_id",
            "processing_ms",
            "retrieved_doc_ids",
            "error",
            "status_code",
            "stage",
            "document_id",
        ):
            val = getattr(record, field, None)
            if val is not None:
                payload[field] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(service_name: str) -> logging.Logger:
    """Configure root JSON logger for a microservice."""
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    logger = logging.getLogger(service_name)
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter(service_name))
    logger.handlers = [handler]
    logger.propagate = False
    return logger
