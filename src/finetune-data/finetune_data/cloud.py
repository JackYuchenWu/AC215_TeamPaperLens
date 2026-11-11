"""Run the dataset build against GCS (the data step of the Vertex AI pipeline).

    python -m finetune_data.cloud --raw-uri gs://<bucket>/raw/v1 --out-uri gs://<bucket>/finetune/v1 \
        [--limit-per-class N] [--data-uri-out /path/written/by/kfp]

1. If `<out-uri>/manifest.json` exists and was built with the same configuration, nothing is rebuilt.
2. Otherwise the raw datasets are downloaded to local disk, `prepare.main()` runs exactly as in
   Docker Compose, and the shards, classes.json, dropped.jsonl and manifest.json are uploaded.
3. The output URI is written to `--data-uri-out` so the next pipeline step can read it.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dishmatch_core import versioning
from dishmatch_core.logging_utils import setup_logging

log = setup_logging("finetune-data.cloud")


def _split(uri: str) -> tuple[str, str]:
    bucket, _, prefix = uri[len("gs://"):].partition("/")
    return bucket, prefix.rstrip("/")


def download_prefix(client, uri: str, dest: Path, workers: int = 16) -> int:
    from google.cloud.storage import transfer_manager

    bucket, prefix = _split(uri)
    names = [b.name[len(prefix) + 1:] for b in client.list_blobs(bucket, prefix=prefix + "/") if not b.name.endswith("/")]
    if not names:
        raise FileNotFoundError(f"nothing under {uri}")
    res = transfer_manager.download_many_to_path(client.bucket(bucket), names, destination_directory=str(dest),
                                                 blob_name_prefix=prefix + "/", max_workers=workers,
                                                 worker_type=transfer_manager.THREAD)
    bad = [(n, r) for n, r in zip(names, res) if isinstance(r, Exception)]
    if bad:
        raise RuntimeError(f"{len(bad)} downloads failed, first: {bad[0]}")
    return len(names)


def upload_dir(client, src: Path, uri: str, workers: int = 16) -> int:
    from google.cloud.storage import transfer_manager

    bucket, prefix = _split(uri)
    files = [str(p.relative_to(src)).replace("\\", "/") for p in src.rglob("*") if p.is_file()]
    res = transfer_manager.upload_many_from_filenames(client.bucket(bucket), files, source_directory=str(src),
                                                      blob_name_prefix=prefix + "/", max_workers=workers,
                                                      worker_type=transfer_manager.THREAD)
    bad = [(n, r) for n, r in zip(files, res) if isinstance(r, Exception)]
    if bad:
        raise RuntimeError(f"{len(bad)} uploads failed, first: {bad[0]}")
    return len(files)


def main(argv: list[str] | None = None) -> None:
    from google.cloud import storage

    from finetune_data import prepare

    p = argparse.ArgumentParser()
    p.add_argument("--raw-uri", required=True)
    p.add_argument("--out-uri", required=True)
    p.add_argument("--limit-per-class", type=int, default=0)
    p.add_argument("--data-uri-out", default="")
    a = p.parse_args(argv)

    version = a.out_uri.rstrip("/").rsplit("/", 1)[-1]
    work = Path(os.environ.get("WORK_DIR", "/tmp/finetune-work"))
    raw, data = work / "raw", work / "data"
    os.environ.update(DATASETS_DIR=str(raw), DATA_DIR=str(data), FT_DATA_VERSION=version,
                      LIMIT_PER_CLASS=str(a.limit_per_class))
    out = data / "finetune" / version
    out.mkdir(parents=True, exist_ok=True)
    client = storage.Client()

    # 1) reuse an identical build
    bucket, prefix = _split(a.out_uri)
    blob = client.bucket(bucket).blob(prefix + "/manifest.json")
    cfg = prepare.load_config()
    if blob.exists():
        remote = json.loads(blob.download_as_text())
        if remote.get("config_hash") == versioning.config_hash(cfg):
            log.info("%s already built with this configuration (fingerprint %s); reusing it",
                     a.out_uri, versioning.content_fingerprint(remote)[:12])
            _emit(a, remote)
            return

    # 2) build
    t0 = time.perf_counter()
    n = download_prefix(client, a.raw_uri, raw)
    log.info("downloaded %d raw files from %s in %.0fs", n, a.raw_uri, time.perf_counter() - t0)
    prepare.main()
    shards = out / "shards"
    n = upload_dir(client, out, a.out_uri)
    log.info("uploaded %d files (%d shards) to %s", n, len(list(shards.glob("*.tar"))), a.out_uri)
    _emit(a, json.loads((out / "manifest.json").read_text()))


def _emit(a: argparse.Namespace, manifest: dict) -> None:
    log.info("dataset %s: %s", a.out_uri, json.dumps(manifest.get("counts")))
    if a.data_uri_out:
        Path(a.data_uri_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.data_uri_out).write_text(a.out_uri)


if __name__ == "__main__":
    main()
