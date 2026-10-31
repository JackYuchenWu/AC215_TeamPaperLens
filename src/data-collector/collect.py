"""data-collector: ingest the Chinese Food Caption dataset into a versioned raw snapshot.

Source: https://huggingface.co/datasets/zmao/chinese_food_caption (720 images; the filename is
the caption). The archive is already in ./data; if it is missing the collector downloads it
from the Hub so the pipeline is reproducible on a fresh machine.

Output: data/raw/<DATA_VERSION>/
    images/<id>.jpg      copied originals
    records.jsonl        one record per image: id, file, caption, dish_name
    manifest.json        dataset id/url, archive SHA-256, config hash, per-file SHA-256
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

from dishmatch_core import paths, versioning
from dishmatch_core.logging_utils import setup_logging, timed

log = setup_logging("data-collector")

DATASET_ID = "zmao/chinese_food_caption"
DATASET_URL = "https://huggingface.co/datasets/zmao/chinese_food_caption/resolve/main/chinese_food_caption.tar.gz"

# Words that make a recipe-site caption read less like a menu entry.
_DROP_WORDS = {
    "recipe", "recipes", "authentic", "easy", "best", "homemade", "quick", "simple", "the",
    "better", "than", "takeout", "style", "cookbook", "from", "my", "our", "favorite", "favourite",
}


def caption_from_filename(filename: str) -> str:
    """Same rule as the dataset's loading script: stem, '-' -> ' ', strip stray numbers."""
    text = Path(filename).stem.replace("-", " ")
    text = re.sub(r"^\d+\s|\s\d+\s|\s\d+$", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def dish_name_from_caption(caption: str, max_words: int = 6) -> str:
    """Turn a recipe caption into a plausible menu entry (title case, short)."""
    words = [w for w in caption.split() if w.lower() not in _DROP_WORDS and not w[0].isdigit()]
    words = words[:max_words] or caption.split()[:max_words]
    small = {"and", "with", "in", "of", "on", "a", "the"}
    return " ".join(w if (i > 0 and w.lower() in small) else w.capitalize() for i, w in enumerate(words))


def ensure_dataset(dataset_dir: Path, archive: Path) -> Path:
    """Return the folder of JPEGs, extracting/downloading the archive when needed."""
    images_dir = dataset_dir / "chinese_foods"
    if images_dir.is_dir() and any(images_dir.glob("*.jpg")):
        log.info("Using local dataset folder %s", images_dir)
        return images_dir
    if not archive.exists():
        log.info("Archive not found; downloading %s", DATASET_URL)
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATASET_URL, archive)  # noqa: S310 - fixed HTTPS URL
    log.info("Extracting %s -> %s", archive, dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(".jpg")]
        for m in members:  # flatten to chinese_foods/<name>.jpg, refusing path traversal
            target = images_dir / Path(m.name).name
            if ".." in Path(m.name).parts:
                continue
            images_dir.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return images_dir


def main() -> None:
    data_root = paths.data_root()
    dataset_dir = Path(os.environ.get("DATASET_DIR", str(data_root / "chinese_food_caption")))
    archive = Path(os.environ.get("DATASET_ARCHIVE", str(data_root / "chinese_food_caption.tar.gz")))
    max_images = int(os.environ.get("MAX_IMAGES", "0"))  # 0 = all
    seed = int(os.environ.get("SEED", "215"))
    out = paths.raw_dir()
    manifest_path = out / "manifest.json"

    config = {
        "stage": "data-collector",
        "dataset": DATASET_ID,
        "source_url": DATASET_URL,
        "max_images": max_images,
        "seed": seed,
        "data_version": paths.data_version(),
    }
    if versioning.manifest_is_current(manifest_path, config) and os.environ.get("FORCE", "false").lower() != "true":
        log.info("Raw snapshot %s is up to date (config hash %s); skipping. Set FORCE=true to redo.",
                 out, versioning.config_hash(config))
        return

    with timed(log, "locating dataset"):
        images_dir = ensure_dataset(dataset_dir, archive)
    files = sorted(images_dir.glob("*.jpg"))
    if not files:
        raise SystemExit(f"No .jpg files found under {images_dir}")
    if max_images > 0:
        import random

        rng = random.Random(seed)
        files = sorted(rng.sample(files, min(max_images, len(files))))
    log.info("Found %d images (using %d)", len(list(images_dir.glob('*.jpg'))), len(files))

    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)

    records = []
    with timed(log, f"copying {len(files)} images"):
        for i, src in enumerate(files):
            image_id = f"img_{i:04d}"
            dst = out / "images" / f"{image_id}.jpg"
            shutil.copyfile(src, dst)
            caption = caption_from_filename(src.name)
            records.append(
                {
                    "id": image_id,
                    "file": f"images/{image_id}.jpg",
                    "source_file": src.name,
                    "caption": caption,
                    "dish_name": dish_name_from_caption(caption),
                }
            )
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with timed(log, "hashing files"):
        file_hashes = versioning.hash_files([out / r["file"] for r in records] + [out / "records.jsonl"], out)
    manifest = {
        **config,
        "config_hash": versioning.config_hash(config),
        "created_at": versioning.utc_now(),
        "archive_sha256": versioning.sha256_file(archive) if archive.exists() else None,
        "n_images": len(records),
        "n_unique_dish_names": len({r["dish_name"].lower() for r in records}),
        "files": file_hashes,
    }
    versioning.write_manifest(manifest_path, manifest)
    log.info("Wrote %s (%d images, archive sha256=%s)", manifest_path, len(records),
             (manifest["archive_sha256"] or "n/a")[:12])
    log.info("Sample records: %s", json.dumps(records[:3], ensure_ascii=False))


if __name__ == "__main__":
    main()
