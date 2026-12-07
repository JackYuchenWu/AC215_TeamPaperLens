"""data-processor: preprocess images, build synthetic menus, run OCR and dish-name extraction.

Input : data/raw/<DATA_VERSION>/        (from data-collector)
Output: data/processed/<DATA_VERSION>/
    images224/<id>.jpg          224x224 RGB (shortest-side resize + center crop)
    menus/menu_###.png|.json    rendered menu + ground truth (items -> image ids)
    ocr/menu_###.json           OCR lines (text, confidence, bbox)
    dishes/menu_###.json        dish names extracted from the OCR lines + recall vs truth
    eval_samples.jsonl          {image_id, image_path, menu_id, dish_name, caption}
    manifest.json               config hash, upstream manifest sha, OCR/extraction metrics
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from pathlib import Path

from PIL import Image, ImageOps

from dishmatch_core import metrics, paths, synth_menu, versioning
from dishmatch_core.logging_utils import setup_logging, timed
from dishmatch_core.menu_parser import RuleBasedMenuParser, get_menu_parser
from dishmatch_core.ocr import get_ocr_engine

log = setup_logging("data-processor")


def preprocess_image(src: Path, dst: Path, size: int) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.fit(im, (size, size), method=Image.BICUBIC, centering=(0.5, 0.5))
        im.save(dst, format="JPEG", quality=92)


def main() -> None:
    raw = paths.raw_dir()
    out = paths.processed_dir()
    raw_manifest_path = raw / "manifest.json"
    raw_manifest = versioning.read_manifest(raw_manifest_path)
    upstream_sha = versioning.content_fingerprint(raw_manifest)

    config = {
        "stage": "data-processor",
        "data_version": paths.data_version(),
        "upstream_fingerprint": upstream_sha,  # content_fingerprint(raw manifest)
        "image_size": int(os.environ.get("IMAGE_SIZE", "224")),
        "dishes_per_menu": int(os.environ.get("DISHES_PER_MENU", "10")),
        "seed": int(os.environ.get("SEED", "215")),
        "ocr_engine": os.environ.get("OCR_ENGINE", "paddle"),
        "menu_parser": os.environ.get("MENU_PARSER", "rules"),
        "run_llm_parser_experiment": os.environ.get("RUN_LLM_PARSER_EXPERIMENT", "false").lower() == "true",
    }
    manifest_path = out / "manifest.json"
    if versioning.manifest_is_current(manifest_path, config) and os.environ.get("FORCE", "false").lower() != "true":
        log.info("Processed data %s is up to date; skipping. Set FORCE=true to redo.", out)
        return

    records = [json.loads(l) for l in (raw / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    log.info("Loaded %d raw records (raw manifest %s)", len(records), upstream_sha[:12])

    if out.exists():
        shutil.rmtree(out)
    for sub in ("images224", "menus", "ocr", "dishes"):
        (out / sub).mkdir(parents=True)

    # 1) image preprocessing ------------------------------------------------------------
    with timed(log, f"preprocessing {len(records)} images to {config['image_size']}px"):
        for r in records:
            preprocess_image(raw / r["file"], out / "images224" / f"{r['id']}.jpg", config["image_size"])

    # 2) synthetic menus with ground truth ------------------------------------------------
    rng = random.Random(config["seed"])
    # Menus must not contain duplicate names; dedupe by lower-cased dish name first.
    by_name: dict[str, list[dict]] = {}
    for r in records:
        by_name.setdefault(r["dish_name"].lower(), []).append(r)
    ids = [r["id"] for r in records]
    rng.shuffle(ids)
    rec_by_id = {r["id"]: r for r in records}
    menus: list[dict] = []
    k = config["dishes_per_menu"]
    pending = ids[:]
    menu_idx = 0
    while pending:
        chunk, used = [], set()
        rest = []
        for image_id in pending:
            name = rec_by_id[image_id]["dish_name"].lower()
            if len(chunk) < k and name not in used:
                chunk.append(image_id)
                used.add(name)
            else:
                rest.append(image_id)
        pending = rest
        menu_id = f"menu_{menu_idx:03d}"
        spec = synth_menu.make_menu_spec(menu_id, [rec_by_id[i]["dish_name"] for i in chunk], rng)
        img = synth_menu.render_menu(spec, rng)
        img.save(out / "menus" / f"{menu_id}.png")
        truth = spec.to_dict()
        truth["items"] = [{"image_id": i, "dish_name": rec_by_id[i]["dish_name"]} for i in chunk]
        (out / "menus" / f"{menu_id}.json").write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
        menus.append(truth)
        menu_idx += 1
    log.info("Rendered %d synthetic menus (%d dishes each)", len(menus), k)

    # 3) OCR -----------------------------------------------------------------------------
    with timed(log, "loading OCR engine"):
        ocr = get_ocr_engine(config["ocr_engine"])
    ocr_times = []
    ocr_results: dict[str, list[str]] = {}
    with timed(log, f"OCR on {len(menus)} menus with {ocr.name}"):
        for m in menus:
            t0 = time.perf_counter()
            with Image.open(out / "menus" / f"{m['menu_id']}.png") as im:
                lines = ocr.read(im)
            ocr_times.append(time.perf_counter() - t0)
            payload = {"menu_id": m["menu_id"], "engine": ocr.name, "lines": [l.to_dict() for l in lines]}
            (out / "ocr" / f"{m['menu_id']}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            ocr_results[m["menu_id"]] = [l.text for l in lines]
    log.info("OCR mean %.2fs/menu, mean %.1f lines", sum(ocr_times) / len(ocr_times),
             sum(len(v) for v in ocr_results.values()) / len(ocr_results))

    # 4) dish-name extraction -------------------------------------------------------------
    parsers = {"rules": RuleBasedMenuParser()}
    if config["menu_parser"] != "rules" or config["run_llm_parser_experiment"]:
        with timed(log, "loading LLM parser"):
            parsers["llm"] = get_menu_parser("llm")
    primary = config["menu_parser"] if config["menu_parser"] in parsers else "rules"
    summary: dict[str, dict] = {name: {"recall": [], "precision": [], "seconds": []} for name in parsers}
    ideal_recall = []
    for m in menus:
        truth_names = m["dish_names"]
        result = {"menu_id": m["menu_id"], "truth": truth_names, "primary_parser": primary, "parsers": {}}
        for name, parser in parsers.items():
            t0 = time.perf_counter()
            names = parser.extract(ocr_results[m["menu_id"]])
            dt = time.perf_counter() - t0
            r = metrics.recall_at_threshold(truth_names, names)
            result["parsers"][name] = {"dish_names": names, "recall": r["recall"], "precision": r["precision"],
                                       "misses": r["misses"], "extras": r["extras"], "seconds": round(dt, 3)}
            summary[name]["recall"].append(r["recall"])
            summary[name]["precision"].append(r["precision"])
            summary[name]["seconds"].append(dt)
        # Upper bound: the rule parser on perfect OCR text (isolates OCR errors from parser errors).
        spec = synth_menu.MenuSpec(m["menu_id"], m["restaurant"], m["sections"], m["style"])
        ideal = parsers["rules"].extract(synth_menu.menu_lines(spec))
        ideal_recall.append(metrics.recall_at_threshold(truth_names, ideal)["recall"])
        result["dish_names"] = result["parsers"][primary]["dish_names"]
        (out / "dishes" / f"{m['menu_id']}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    extraction_metrics = {
        name: {
            "mean_recall": round(sum(s["recall"]) / len(s["recall"]), 4),
            "mean_precision": round(sum(s["precision"]) / len(s["precision"]), 4),
            "mean_seconds": round(sum(s["seconds"]) / len(s["seconds"]), 3),
        }
        for name, s in summary.items()
    }
    extraction_metrics["rules_on_perfect_ocr"] = {"mean_recall": round(sum(ideal_recall) / len(ideal_recall), 4)}
    for name, mtr in extraction_metrics.items():
        log.info("Extraction [%s]: %s", name, mtr)

    # 5) eval samples + manifest ------------------------------------------------------------
    with open(out / "eval_samples.jsonl", "w", encoding="utf-8") as f:
        for m in menus:
            for it in m["items"]:
                r = rec_by_id[it["image_id"]]
                row = {"image_id": r["id"], "image_path": f"images224/{r['id']}.jpg", "menu_id": m["menu_id"],
                       "dish_name": r["dish_name"], "caption": r["caption"], "split": "eval"}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with timed(log, "hashing outputs"):
        files = [p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json"]
        file_hashes = versioning.hash_files(files, out)
    manifest = {
        **config,
        "config_hash": versioning.config_hash(config),
        "created_at": versioning.utc_now(),
        "upstream": {"stage": "data-collector", "manifest": str(raw_manifest_path), "dataset": raw_manifest.get("dataset"),
                     "archive_sha256": raw_manifest.get("archive_sha256")},
        "ocr_engine_used": ocr.name,
        "n_images": len(records),
        "n_menus": len(menus),
        "metrics": {"ocr_mean_seconds_per_menu": round(sum(ocr_times) / len(ocr_times), 3), "extraction": extraction_metrics},
        "files": file_hashes,
    }
    versioning.write_manifest(manifest_path, manifest)
    log.info("Wrote %s", manifest_path)


if __name__ == "__main__":
    main()
