import logging
import os
import sys
import time
from contextlib import contextmanager


def setup_logging(name: str) -> logging.Logger:
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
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
