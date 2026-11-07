"""Copy the dataset from GCS to local disk once at job start.

Reading 4 GB of shards sequentially from local disk is faster and more predictable than through the
Cloud Storage FUSE mount, and does not depend on how the mount lists folders. Outputs still go to
$AIP_MODEL_DIR through the mount (small files, written once).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

log = logging.getLogger("finetune")


def stage_dataset(uri: str, local_root: str = "/tmp/finetune-data", workers: int = 16) -> str:
    """gs://bucket/prefix -> local folder with the same layout; returns the local path."""
    if not uri.startswith("gs://"):
        return uri
    from google.cloud import storage
    from google.cloud.storage import transfer_manager

    bucket_name, _, prefix = uri[len("gs://"):].partition("/")
    prefix = prefix.rstrip("/") + "/"
    dest = Path(local_root)
    t0 = time.perf_counter()
    client = storage.Client()
    blobs = [b for b in client.list_blobs(bucket_name, prefix=prefix) if not b.name.endswith("/")]
    if not blobs:
        raise FileNotFoundError(f"nothing under {uri} (run make finetune-data-upload)")
    names = [b.name[len(prefix):] for b in blobs]
    results = transfer_manager.download_many_to_path(client.bucket(bucket_name), [b.name for b in blobs],
                                                     destination_directory=str(dest), blob_name_prefix=prefix,
                                                     max_workers=workers, worker_type=transfer_manager.THREAD)
    errors = [(n, r) for n, r in zip(names, results) if isinstance(r, Exception)]
    if errors:
        raise RuntimeError(f"{len(errors)} downloads failed, first: {errors[0]}")
    size = sum(b.size or 0 for b in blobs)
    log.info("staged %d files (%.1f GB) from %s in %.0fs", len(blobs), size / 1e9, uri, time.perf_counter() - t0)
    return str(dest)
