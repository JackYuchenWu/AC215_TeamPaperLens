"""finetune-data: build the SigLIP fine-tuning dataset.

Input : DATASETS_DIR (default /datasets)  BD-Food33/, CNFOOD-241.zip, chinese_food_caption/
Output: DATA_DIR/finetune/<FT_DATA_VERSION>/
    shards/{train,val,test}-NNNNN.tar   WebDataset shards: <key>.jpg (max side 448, JPEG q90) + <key>.json
    classes.json                        global class list: id, source, key, names_en, names_zh
    dropped.jsonl                       every input that was skipped, with the reason
    manifest.json                       config hash, input fingerprint, counts, dedupe stats, shard sha256

Selection (seeded, per class)
    cnfood241  train: CN_TRAIN_PER_CLASS from the official train split; val: CN_VAL_PER_CLASS more
               from the official train split; test: up to CN_TEST_PER_CLASS from the official val split.
    bd33       everything, near-duplicates removed, then split BD_SPLIT (train/val/test) per class.
    ccap       all 720 photos, test only (regression check for the photos used since MS2).

Dedupe (perceptual hash)
    BD-Food33 is web-scraped: images within BD_PHASH_DISTANCE bits are one group; a group keeps one
    image, or none if it spans several classes. Across everything, identical hashes are merged the
    same way, preferring test over val over train, so no test photo also appears in training.

    docker compose -f docker-compose.pipeline.yml run --rm finetune-data
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from dishmatch_core import versioning
from dishmatch_core.logging_utils import setup_logging

from finetune_data import dedupe, images, shards, sources

log = setup_logging("finetune-data")

SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def load_config() -> dict:
    split = [float(x) for x in os.environ.get("BD_SPLIT", "0.70,0.15,0.15").split(",")]
    return {
        "stage": "finetune-data",
        "naming_version": sources.NAMING_VERSION,
        "ft_data_version": os.environ.get("FT_DATA_VERSION", "v1"),
        "seed": env_int("SEED", 215),
        "cn_train_per_class": env_int("CN_TRAIN_PER_CLASS", 300),
        "cn_val_per_class": env_int("CN_VAL_PER_CLASS", 15),
        "cn_test_per_class": env_int("CN_TEST_PER_CLASS", 40),
        "bd_split": split,
        "bd_phash_distance": env_int("BD_PHASH_DISTANCE", 6),
        "max_side": env_int("MAX_SIDE", 448),
        "jpeg_quality": env_int("JPEG_QUALITY", 90),
        "min_side": env_int("MIN_SIDE", 64),
        "shard_size": env_int("SHARD_SIZE", 2000),
        "include_ccap": os.environ.get("INCLUDE_CCAP", "true").lower() == "true",
        # smoke tests: cap every class of every source (0 = no cap)
        "limit_per_class": env_int("LIMIT_PER_CLASS", 0),
    }


# --- worker ------------------------------------------------------------------------------------

_W: dict = {}


def _init_worker(root: str, staging: str, cfg: dict) -> None:
    _W.update(root=Path(root), staging=Path(staging), cfg=cfg)


def _work(task: tuple[int, str]) -> dict:
    idx, ref = task
    cfg = _W["cfg"]
    try:
        data = images.read_bytes(_W["root"], ref, sources.CN_ZIP)
    except Exception as exc:  # noqa: BLE001
        return {"idx": idx, "error": f"read: {type(exc).__name__}: {exc}"}
    out = images.process(data, cfg["max_side"], cfg["jpeg_quality"], cfg["min_side"])
    out["idx"] = idx
    jpeg = out.pop("jpeg", None)
    if jpeg is not None:
        (_W["staging"] / f"{idx:07d}.jpg").write_bytes(jpeg)
    return out


# --- selection -----------------------------------------------------------------------------------

def select(items: list[sources.Item], cfg: dict) -> list[tuple[sources.Item, str]]:
    """-> [(item, split)] with split in train/val/test, or 'bd' for BD items (split after dedupe)."""
    by_class: dict[tuple[str, str], list[sources.Item]] = defaultdict(list)
    for it in items:
        by_class[(it.source, it.class_key)].append(it)
    cap = cfg["limit_per_class"]
    chosen: list[tuple[sources.Item, str]] = []
    for (source, key), its in sorted(by_class.items()):
        rng = random.Random(f"{cfg['seed']}-{source}-{key}")
        if source == "cnfood241":
            tr = [i for i in its if i.origin_split == "train"]
            te = [i for i in its if i.origin_split == "val"]
            rng.shuffle(tr)
            rng.shuffle(te)
            n_tr, n_va, n_te = cfg["cn_train_per_class"], cfg["cn_val_per_class"], cfg["cn_test_per_class"]
            if cap:
                n_tr, n_va, n_te = min(n_tr, cap), min(n_va, max(1, cap // 4)), min(n_te, max(1, cap // 4))
            chosen += [(i, "val") for i in tr[:n_va]]
            chosen += [(i, "train") for i in tr[n_va:n_va + n_tr]]
            chosen += [(i, "test") for i in te[:n_te]]
        elif source == "bd33":
            if cap:
                rng.shuffle(its)
                its = sorted(its[:cap], key=lambda i: i.ref)
            chosen += [(i, "bd") for i in its]
        else:  # ccap
            chosen += [(i, "test") for i in (its[:cap] if cap else its)]
    return chosen


def split_bd(idxs: list[int], fractions: list[float], rng: random.Random) -> dict[int, str]:
    idxs = idxs[:]
    rng.shuffle(idxs)
    n = len(idxs)
    n_te = max(1, round(n * fractions[2])) if n >= 3 else 0
    n_va = max(1, round(n * fractions[1])) if n >= 3 else 0
    out = {i: "test" for i in idxs[:n_te]}
    out.update({i: "val" for i in idxs[n_te:n_te + n_va]})
    out.update({i: "train" for i in idxs[n_te + n_va:]})
    return out


# --- main ------------------------------------------------------------------------------------------

def main() -> None:
    cfg = load_config()
    root = Path(os.environ.get("DATASETS_DIR", "/datasets"))
    out = Path(os.environ.get("DATA_DIR", "/data")) / "finetune" / cfg["ft_data_version"]
    manifest_path = out / "manifest.json"
    if versioning.manifest_is_current(manifest_path, cfg) and os.environ.get("FORCE", "false").lower() != "true":
        log.info("Fine-tuning data %s is up to date; skipping. Set FORCE=true to redo.", out)
        return
    t_start = time.perf_counter()

    # 1) enumerate sources and assign global class ids
    loaders = [sources.bd33, sources.cnfood241] + ([sources.ccap] if cfg["include_ccap"] else [])
    classes: list[sources.ClassInfo] = []
    items: list[sources.Item] = []
    for load in loaders:
        c, i = load(root)
        log.info("%s: %d classes, %d images", load.__name__, len(c), len(i))
        classes += c
        items += i
    sources.check_unique_names(classes)
    class_id = {(c.source, c.key): n for n, c in enumerate(classes)}

    chosen = select(items, cfg)
    log.info("Selected %d images (%s)", len(chosen), dict(Counter(f"{i.source}/{s}" for i, s in chosen)))

    # 2) decode, resize, hash in parallel; JPEGs go to a staging folder
    if out.exists():
        shutil.rmtree(out)
    staging = out / "_staging"
    staging.mkdir(parents=True)
    workers = env_int("WORKERS", os.cpu_count() or 4)
    results: dict[int, dict] = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(root), str(staging), cfg)) as pool:
        for n, r in enumerate(pool.map(_work, [(k, it.ref) for k, (it, _) in enumerate(chosen)], chunksize=64), 1):
            results[r["idx"]] = r
            if n % 5000 == 0:
                log.info("  processed %d / %d (%.0f img/s)", n, len(chosen), n / (time.perf_counter() - t0))
    log.info("Decoded %d images in %.0fs with %d workers", len(chosen), time.perf_counter() - t0, workers)

    dropped: list[dict] = []

    def drop(k: int, reason: str) -> None:
        it = chosen[k][0]
        dropped.append({"ref": it.ref, "source": it.source, "class_key": it.class_key, "reason": reason})

    ok = []
    for k in range(len(chosen)):
        if "error" in results[k]:
            drop(k, results[k]["error"])
        else:
            ok.append(k)

    # 3) BD near-duplicates, then BD splits
    split: dict[int, str] = {k: chosen[k][1] for k in ok}
    bd = [k for k in ok if chosen[k][0].source == "bd33"]
    groups = dedupe.near_duplicate_groups([results[k]["phash"] for k in bd], cfg["bd_phash_distance"])
    keep_bd: list[int] = []
    stats = Counter()
    for members in dedupe.members(groups).values():
        ks = [bd[m] for m in members]
        if len({chosen[k][0].class_key for k in ks}) > 1:
            for k in ks:
                drop(k, "bd near-duplicate across classes")
                split.pop(k)
            stats["bd_cross_class_groups"] += 1
            continue
        keep_bd.append(ks[0])
        for k in ks[1:]:
            drop(k, "bd near-duplicate")
            split.pop(k)
            stats["bd_near_duplicates_removed"] += 1
    by_bd_class: dict[str, list[int]] = defaultdict(list)
    for k in keep_bd:
        by_bd_class[chosen[k][0].class_key].append(k)
    for key, ks in sorted(by_bd_class.items()):
        split.update(split_bd(sorted(ks), cfg["bd_split"], random.Random(f"{cfg['seed']}-bd-split-{key}")))

    # 4) exact perceptual-hash duplicates across everything (train/test leakage, cross-source copies)
    kept = sorted(split)
    for members in dedupe.members(dedupe.exact_groups([results[k]["phash"] for k in kept])).values():
        if len(members) == 1:
            continue
        ks = [kept[m] for m in members]
        labels = {(chosen[k][0].source, chosen[k][0].class_key) for k in ks}
        if len(labels) > 1:
            # conflicting labels: keep only eval-only ccap photos, drop the rest
            for k in ks:
                if chosen[k][0].source != "ccap":
                    drop(k, "exact duplicate with a different label")
                    split.pop(k)
                    stats["exact_cross_label_removed"] += 1
            continue
        ks.sort(key=lambda k: (SPLIT_PRIORITY[split[k]], k))
        for k in ks[1:]:
            drop(k, f"exact duplicate of a {split[ks[0]]} image")
            split.pop(k)
            stats["exact_duplicates_removed"] += 1
    log.info("Dedupe: %s", dict(stats))

    # 5) shards
    per_split: dict[str, list[int]] = defaultdict(list)
    for k, s in split.items():
        per_split[s].append(k)
    random.Random(cfg["seed"]).shuffle(per_split["train"])
    shard_dir = out / "shards"
    counts: dict[str, dict[str, int]] = {}
    shard_paths: list[Path] = []
    for s in ("train", "val", "test"):
        ks = per_split[s] if s == "train" else sorted(per_split[s], key=lambda k: (chosen[k][0].source, k))
        samples = []
        for k in ks:
            it = chosen[k][0]
            meta = {"class_id": class_id[(it.source, it.class_key)], "source": it.source, "split": s,
                    "src": it.ref, "src_sha256": results[k]["src_sha256"], "size": results[k]["size"]}
            samples.append((f"{it.source}_{k:07d}", (staging / f"{k:07d}.jpg").read_bytes(), meta))
        shard_paths += shards.write_shards(samples, shard_dir, s, cfg["shard_size"])
        counts[s] = dict(Counter(chosen[k][0].source for k in ks))
        log.info("%s: %d images in %d shards %s", s, len(ks), -(-len(ks) // cfg["shard_size"]), counts[s])
    shutil.rmtree(staging)

    # 6) metadata + manifest
    class_rows = [{"id": n, **asdict(c)} for n, c in enumerate(classes)]
    (out / "classes.json").write_text(json.dumps(class_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "dropped.jsonl", "w", encoding="utf-8") as f:
        for d in dropped:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    input_fp = versioning.sha256_bytes("\n".join(sorted(r["src_sha256"] for r in results.values())).encode())
    files = versioning.hash_files(shard_paths + [out / "classes.json"], out)
    manifest = {
        **cfg,
        "config_hash": versioning.config_hash(cfg),
        "created_at": versioning.utc_now(),
        "inputs": {
            "datasets_dir": str(root),
            "bd33": sources.BD_DIR, "cnfood241": sources.CN_ZIP, "ccap": sources.CCAP_DIR if cfg["include_ccap"] else None,
            "cnfood241_zip_bytes": (root / sources.CN_ZIP).stat().st_size,
            "input_fingerprint": input_fp,      # sha256 over the sha256 of every selected source file
        },
        "n_classes": {src: sum(1 for c in classes if c.source == src) for src in ("bd33", "cnfood241", "ccap")},
        "class_notes": {c.key: c.note for c in classes if c.note},
        "counts": counts,
        "dedupe": dict(stats),
        "dropped": dict(Counter(d["reason"].split(":")[0] for d in dropped)),
        "seconds": round(time.perf_counter() - t_start, 1),
        "files": files,
    }
    versioning.write_manifest(manifest_path, manifest)
    log.info("Wrote %s (fingerprint %s) in %.0fs", manifest_path, versioning.content_fingerprint(manifest)[:12],
             time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
