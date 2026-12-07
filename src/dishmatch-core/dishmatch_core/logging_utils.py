import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """One JSON object per line. On Cloud Run, Cloud Logging turns each line into a structured
    entry: `severity` and `message` are recognised, every other key becomes a filterable field of
    jsonPayload (e.g. jsonPayload.event="request" AND jsonPayload.status>=500)."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {"severity": record.levelname, "message": record.getMessage(), "logger": record.name,
                 "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds")}
        entry.update(getattr(record, "fields", None) or {})
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


def setup_logging(name: str) -> logging.Logger:
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    handler = logging.StreamHandler(sys.stdout)
    if os.environ.get("LOG_FORMAT", "text").lower() == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                                               datefmt="%Y-%m-%d %H:%M:%S"))
    logging.basicConfig(level=level, handlers=[handler], force=True)
    # Quiet very chatty third-party loggers.
    for noisy in ("httpx", "urllib3", "filelock", "fsspec", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger(name)


@contextmanager
def timed(logger: logging.Logger, label: str):
    """Log how long a block took."""
    start = time.perf_counter()
    yield
    logger.info("%s took %.2fs", label, time.perf_counter() - start)
