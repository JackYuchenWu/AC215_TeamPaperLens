"""model-training: adapt CLIP (zero-shot) to dish-to-menu matching and log early experiments.

No weights are updated at this milestone: the baseline is zero-shot CLIP, "adapted" through
prompt templates and the candidate set. The experiment grid is

    CLIP model  x  prompt template  x  candidate source (oracle names vs OCR-extracted names)

plus a dataset-wide text->image retrieval check. Reference image embeddings of the primary
model are stored in ChromaDB so the API can offer image->image retrieval.

Input : data/processed/<DATA_VERSION>/
Output: data/models/<MODEL_VERSION>/
    experiment_log.json   every run with hyperparameters, metrics and timings
    metrics.md            human-readable summary
    model_card.json       primary model, chosen template, data lineage (used by api-service)
    embeddings/<model>.npz image embeddings (ids + vectors)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from dishmatch_core import metrics, paths, versioning
from dishmatch_core.chroma_utils import collection_name, get_chroma_client
from dishmatch_core.clip_matcher import PROMPT_TEMPLATES, ClipMatcher
from dishmatch_core.logging_utils import setup_logging, timed

log = setup_logging("model-training")


def load_samples(processed: Path) -> list[dict]:
    return [json.loads(l) for l in (processed / "eval_samples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def load_candidates(processed: Path, menu_ids: set[str]) -> dict[str, dict[str, list[str]]]:
    """menu_id -> {"oracle": [...], "ocr": [...]}"""
    out = {}
    for mid in menu_ids:
        truth = json.loads((processed / "menus" / f"{mid}.json").read_text(encoding="utf-8"))
        dishes = json.loads((processed / "dishes" / f"{mid}.json").read_text(encoding="utf-8"))
        out[mid] = {"oracle": truth["dish_names"], "ocr": dishes["dish_names"]}
    return out


def evaluate_menu_ranking(matcher: ClipMatcher, img_vecs: np.ndarray, samples: list[dict],
                          candidates: dict, source: str, template: str) -> dict:
    """Rank each sample's menu candidates against its photo; return top-k metrics."""
    text_cache: dict[str, np.ndarray] = {}
    ranks, examples = [], []
    for i, s in enumerate(samples):
        names = candidates[s["menu_id"]][source]
        if not names:
            ranks.append(None)
            continue
        key = s["menu_id"]
        if key not in text_cache:
            text_cache[key] = matcher.embed_texts(names, template)
        ranking = matcher.rank_from_embeddings(img_vecs[i], text_cache[key], names)
        rank = metrics.rank_of_truth([r["name"] for r in ranking], s["dish_name"])
        ranks.append(rank)
        if len(examples) < 3:
            examples.append({"image_id": s["image_id"], "truth": s["dish_name"], "rank": rank,
                             "top3": [{"name": r["name"], "score": round(r["score"], 3)} for r in ranking[:3]]})
    summary = metrics.summarize_ranks(ranks)
    summary["examples"] = examples
    return summary


def evaluate_global_retrieval(matcher: ClipMatcher, img_vecs: np.ndarray, samples: list[dict], template: str) -> dict:
    """Text -> image retrieval over the whole dataset: does the dish name find its own photo?"""
    names = [s["dish_name"] for s in samples]
    txt = matcher.embed_texts(names, template)
    sims = txt @ img_vecs.T  # (n_text, n_img)
    ranks = []
    for i in range(len(samples)):
        order = np.argsort(-sims[i])
        ranks.append(int(np.where(order == i)[0][0]) + 1)
    out = metrics.summarize_ranks(ranks, ks=(1, 5, 10))
    out.pop("not_in_candidates", None)
    return out


def main() -> None:
    processed = paths.processed_dir()
    out = paths.models_dir()
    proc_manifest_path = processed / "manifest.json"
    proc_manifest = versioning.read_manifest(proc_manifest_path)
    upstream_sha = versioning.content_fingerprint(proc_manifest)

    models = [m.strip() for m in os.environ.get("CLIP_MODELS", "openai/clip-vit-base-patch32").split(",") if m.strip()]
    primary = os.environ.get("PRIMARY_CLIP_MODEL", models[0])
    templates = [t.strip() for t in os.environ.get("PROMPT_TEMPLATES", ",".join(PROMPT_TEMPLATES)).split(",") if t.strip()]
    config = {
        "stage": "model-training",
        "data_version": paths.data_version(),
        "model_version": paths.model_version(),
        "upstream_fingerprint": upstream_sha,  # content_fingerprint(processed manifest)
        "clip_models": models,
        "primary_clip_model": primary,
        "prompt_templates": templates,
        "candidate_sources": ["oracle", "ocr"],
        "max_eval_samples": int(os.environ.get("MAX_EVAL_SAMPLES", "0")),
    }
    manifest_path = out / "manifest.json"
    if versioning.manifest_is_current(manifest_path, config) and os.environ.get("FORCE", "false").lower() != "true":
        log.info("Model artifacts %s are up to date; skipping. Set FORCE=true to redo.", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "embeddings").mkdir(exist_ok=True)

    samples = load_samples(processed)
    if config["max_eval_samples"]:
        samples = samples[: config["max_eval_samples"]]
    candidates = load_candidates(processed, {s["menu_id"] for s in samples})
    log.info("Evaluating %d samples over %d menus; models=%s; templates=%s", len(samples), len(candidates), models, templates)

    runs = []
    primary_vecs = None
    for model_name in models:
        with timed(log, f"loading {model_name}"):
            matcher = ClipMatcher(model_name)
        t0 = time.perf_counter()
        images = [Image.open(processed / s["image_path"]) for s in samples]
        img_vecs = matcher.embed_images(images)
        for im in images:
            im.close()
        embed_seconds = time.perf_counter() - t0
        log.info("%s: embedded %d images in %.1fs (%.3fs/img)", model_name, len(samples), embed_seconds,
                 embed_seconds / len(samples))
        np.savez_compressed(out / "embeddings" / f"{model_name.replace('/', '__')}.npz",
                            ids=np.array([s["image_id"] for s in samples]), vectors=img_vecs.astype(np.float32))
        if model_name == primary:
            primary_vecs = img_vecs

        for template in templates:
            glob = evaluate_global_retrieval(matcher, img_vecs, samples, template)
            for source in config["candidate_sources"]:
                t1 = time.perf_counter()
                res = evaluate_menu_ranking(matcher, img_vecs, samples, candidates, source, template)
                run = {
                    "model": model_name, "prompt_template": template, "prompt": PROMPT_TEMPLATES.get(template, template),
                    "candidates": source, "n_samples": res["n"],
                    "menu_top1_acc": round(res["top1_acc"], 4), "menu_top3_acc": round(res["top3_acc"], 4),
                    "menu_top5_acc": round(res["top5_acc"], 4), "menu_mrr": round(res["mrr"], 4),
                    "truth_missing_from_candidates": res["not_in_candidates"],
                    "global_text2img_recall1": round(glob["top1_acc"], 4), "global_text2img_recall5": round(glob["top5_acc"], 4),
                    "global_text2img_recall10": round(glob["top10_acc"], 4), "global_text2img_mrr": round(glob["mrr"], 4),
                    "image_embed_seconds_per_img": round(embed_seconds / len(samples), 4),
                    "ranking_seconds": round(time.perf_counter() - t1, 2),
                    "examples": res["examples"],
                }
                runs.append(run)
                log.info("RUN model=%s template=%s candidates=%s -> top1=%.3f top3=%.3f mrr=%.3f | global R@1=%.3f R@5=%.3f",
                         model_name, template, source, run["menu_top1_acc"], run["menu_top3_acc"], run["menu_mrr"],
                         run["global_text2img_recall1"], run["global_text2img_recall5"])
        del matcher

    # pick the best (model, template) for the primary model on OCR candidates -> what the API will use
    primary_runs = [r for r in runs if r["model"] == primary and r["candidates"] == "ocr"]
    best = max(primary_runs, key=lambda r: (r["menu_top1_acc"], r["menu_mrr"]))
    best_overall = max(runs, key=lambda r: (r["menu_top1_acc"], r["menu_mrr"]))
    log.info("Best primary config: template=%s top1=%.3f | best overall: %s/%s/%s top1=%.3f",
             best["prompt_template"], best["menu_top1_acc"], best_overall["model"], best_overall["prompt_template"],
             best_overall["candidates"], best_overall["menu_top1_acc"])

    # ChromaDB index of the primary model's image embeddings ---------------------------------
    chroma_info = {"indexed": False}
    if os.environ.get("SKIP_CHROMA", "false").lower() != "true" and primary_vecs is not None:
        try:
            client = get_chroma_client()
            name = collection_name(paths.data_version(), primary)
            try:
                client.delete_collection(name)
            except Exception:  # noqa: BLE001 - collection may not exist yet
                pass
            col = client.create_collection(name, metadata={"hnsw:space": "cosine", "model": primary,
                                                           "data_version": paths.data_version()})
            for i in range(0, len(samples), 100):
                chunk = samples[i : i + 100]
                col.add(ids=[s["image_id"] for s in chunk], embeddings=primary_vecs[i : i + 100].tolist(),
                        metadatas=[{"dish_name": s["dish_name"], "caption": s["caption"], "menu_id": s["menu_id"],
                                    "image_path": s["image_path"]} for s in chunk])
            chroma_info = {"indexed": True, "collection": name, "count": col.count()}
            log.info("Indexed %d embeddings in ChromaDB collection %s", col.count(), name)
        except Exception as exc:  # noqa: BLE001
            log.warning("ChromaDB indexing skipped: %s", exc)
            chroma_info = {"indexed": False, "error": str(exc)}

    # artifacts ------------------------------------------------------------------------------
    experiment_log = {"created_at": versioning.utc_now(), "config": config, "data_lineage": {
        "processed_fingerprint": upstream_sha, "ocr_engine_used": proc_manifest.get("ocr_engine_used"),
        "extraction_metrics": proc_manifest.get("metrics", {}).get("extraction"), "n_images": proc_manifest.get("n_images"),
        "n_menus": proc_manifest.get("n_menus")}, "runs": runs, "best_primary": best, "best_overall": best_overall,
        "chroma": chroma_info}
    (out / "experiment_log.json").write_text(json.dumps(experiment_log, indent=2, ensure_ascii=False), encoding="utf-8")

    model_card = {
        "model_version": paths.model_version(), "data_version": paths.data_version(), "created_at": experiment_log["created_at"],
        "task": "rank menu dish names against a dish photo (zero-shot CLIP)", "model": primary,
        "prompt_template": best["prompt_template"], "prompt": best["prompt"],
        "ocr_engine": proc_manifest.get("ocr_engine_used"), "menu_parser": proc_manifest.get("menu_parser"),
        "metrics": {k: best[k] for k in best if k.startswith(("menu_", "global_"))},
        "processed_fingerprint": upstream_sha, "chroma": chroma_info,
    }
    (out / "model_card.json").write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    lines = ["# Baseline experiments (zero-shot CLIP)", "",
             f"Data version `{paths.data_version()}` ({proc_manifest.get('n_images')} images, "
             f"{proc_manifest.get('n_menus')} synthetic menus), "
             f"OCR engine `{proc_manifest.get('ocr_engine_used')}`, parser `{proc_manifest.get('menu_parser')}`.", "",
             "| model | template | candidates | top-1 | top-3 | MRR | missing | global R@1 | global R@5 | s/img |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        lines.append(f"| {r['model'].split('/')[-1]} | {r['prompt_template']} | {r['candidates']} "
                     f"| {r['menu_top1_acc']:.3f} | {r['menu_top3_acc']:.3f} | {r['menu_mrr']:.3f} "
                     f"| {r['truth_missing_from_candidates']} | {r['global_text2img_recall1']:.3f} "
                     f"| {r['global_text2img_recall5']:.3f} | {r['image_embed_seconds_per_img']:.3f} |")
    lines += ["", f"**Chosen for the API:** `{primary}` with template `{best['prompt_template']}` "
              f"(top-1 {best['menu_top1_acc']:.3f} on OCR candidates, "
              f"{best['truth_missing_from_candidates']} samples whose true name the OCR/parser lost).",
              "", "*top-k* = true dish within the top k of its menu's candidates (chance = 1/dishes-per-menu). "
              "*missing* = samples whose true name was not among the OCR-extracted candidates "
              "(an upper bound on what better OCR/parsing could recover). "
              "*global R@k* = text-to-image retrieval of the right photo among all images."]
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    files = [p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json"]
    versioning.write_manifest(manifest_path, {**config, "config_hash": versioning.config_hash(config),
                                              "created_at": experiment_log["created_at"],
                                              "files": versioning.hash_files(files, out)})
    log.info("Wrote %s, metrics.md, model_card.json, manifest.json", out / "experiment_log.json")


if __name__ == "__main__":
    main()
