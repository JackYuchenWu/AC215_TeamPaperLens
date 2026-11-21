"""Compare decision models on synthetic menus built from the dish dataset.

    cd src/model-training && uv run python eval_decision.py --menus 20 --per-menu 10 \
        --siglip google/siglip2-base-patch16-256 google/siglip2-so400m-patch16-384

Pipeline per menu: render a synthetic menu from dataset dish names -> read it with the real
stage 1 (Qwen3.5-4B via vLLM, cached on disk) -> for every dish photo on that menu rank the
extracted items with each decider:

    d1          LiquidAI d1-2B through d1-server (the pipeline's current stage 2)
    qwen        Qwen3.5-4B as a judge: lettered options, first-token log-probabilities
    siglip:<m>  cosine similarity between the photo and the item text (two text variants)

Metrics: top-1, top-3, MRR over samples whose true dish survived stage 1, plus mean latency.
Needs the tunnel (make tunnel), .env, and data/raw/v1 from the collector.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "api-service"))

from PIL import Image  # noqa: E402

from dishmatch_core import decision, merge, prompts, synth_menu  # noqa: E402
from dishmatch_core.labels import normalize_name  # noqa: E402
from dishmatch_core.preprocess import load_image, resize_max_side, to_jpeg_bytes  # noqa: E402
from dishmatch_core.schemas import Candidate, MenuDoc  # noqa: E402


def load_env() -> None:
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.split("#")[0].strip())
    for k in ("VLLM_URL", "D1_URL", "SCORER_URL"):
        if "host.docker.internal" in os.environ.get(k, ""):
            os.environ[k] = os.environ[k].replace("host.docker.internal", "localhost")


# --- data ----------------------------------------------------------------------------------

def build_menus(records: list[dict], n_menus: int, per_menu: int, seed: int, out: Path) -> list[dict]:
    """Same grouping as the MS2 processor: shuffle, one dish name per menu, render, save truth."""
    rng = random.Random(seed)
    ids = [r["id"] for r in records]
    rng.shuffle(ids)
    by_id = {r["id"]: r for r in records}
    menus, pending, idx = [], ids[:], 0
    (out / "menus").mkdir(parents=True, exist_ok=True)
    while pending and len(menus) < n_menus:
        chunk, used, rest = [], set(), []
        for image_id in pending:
            name = by_id[image_id]["dish_name"].lower()
            if len(chunk) < per_menu and name not in used:
                chunk.append(image_id)
                used.add(name)
            else:
                rest.append(image_id)
        pending = rest
        menu_id = f"menu_{idx:03d}"
        png = out / "menus" / f"{menu_id}.png"
        truth_path = out / "menus" / f"{menu_id}.json"
        if not png.exists():
            spec = synth_menu.make_menu_spec(menu_id, [by_id[i]["dish_name"] for i in chunk], rng)
            synth_menu.render_menu(spec, rng).save(png)
            truth = spec.to_dict()
            truth["items"] = [{"image_id": i, "dish_name": by_id[i]["dish_name"], "file": by_id[i]["file"]} for i in chunk]
            truth_path.write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
        else:  # keep deterministic rng consumption comparable: re-make spec without rendering
            synth_menu.make_menu_spec(menu_id, [by_id[i]["dish_name"] for i in chunk], rng)
        menus.append(json.loads(truth_path.read_text(encoding="utf-8")))
        idx += 1
    return menus


def match_truth(cands: list[Candidate], dish_name: str) -> str | None:
    """Id of the extracted item that is the true dish (exact normalized match, then token overlap)."""
    target = normalize_name(dish_name)
    for c in cands:
        if normalize_name(c.name_original) == target or normalize_name(c.name_english) == target:
            return c.id
    tw = set(target.split())
    best, best_score = None, 0.0
    for c in cands:
        cw = set(normalize_name(c.name_original).split())
        score = len(tw & cw) / max(1, len(tw | cw))
        if score > best_score:
            best, best_score = c.id, score
    return best if best_score >= 0.6 else None


def rank_of(scores: dict[str, float], true_id: str) -> int | None:
    order = sorted(scores, key=scores.get, reverse=True)
    return order.index(true_id) + 1 if true_id in order else None


# --- deciders ------------------------------------------------------------------------------

class SiglipScorer:
    def __init__(self, model_id: str):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.model_id = model_id
        self.torch = torch
        self.model = AutoModel.from_pretrained(model_id).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self._text_cache: dict[tuple[str, ...], "torch.Tensor"] = {}

    def image(self, im: Image.Image):
        with self.torch.no_grad():
            inputs = self.processor(images=im, return_tensors="pt")
            f = self.model.get_image_features(**inputs)
        return f / f.norm(dim=-1, keepdim=True)

    def texts(self, texts: list[str]):
        # SigLIP's text tower was trained on lower-cased text: Title Case names score near chance.
        # The template is the usual zero-shot prompt for food classes.
        texts = [f"a photo of {t.strip().lower()}, a type of food." for t in texts]
        key = tuple(texts)
        if key not in self._text_cache:
            with self.torch.no_grad():
                inputs = self.processor(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                f = self.model.get_text_features(**inputs)
            self._text_cache[key] = f / f.norm(dim=-1, keepdim=True)
        return self._text_cache[key]

    def scores(self, im_feat, texts: list[str], ids: list[str]) -> dict[str, float]:
        sims = (self.texts(texts) @ im_feat.T).squeeze(-1)
        probs = self.torch.softmax(sims * 100.0, dim=0)  # CLIP-style temperature; only the order matters for top-k
        return {cid: float(p) for cid, p in zip(ids, probs)}


async def main() -> int:
    load_env()
    from api.clients.d1 import D1Client
    from api.clients.vllm import VllmMenuReader
    from api.config import Settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--menus", type=int, default=20)
    ap.add_argument("--per-menu", type=int, default=10)
    ap.add_argument("--seed", type=int, default=215)
    ap.add_argument("--siglip", nargs="*", default=[])
    ap.add_argument("--skip-d1", action="store_true")
    ap.add_argument("--skip-qwen", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "data" / "eval_v2"))
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    lines = (data / "raw" / "v1" / "records.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    menus = build_menus(records, args.menus, args.per_menu, args.seed, out)
    print(f"{len(menus)} menus x {args.per_menu} dishes = {sum(len(m['items']) for m in menus)} samples")

    s = Settings()
    reader = VllmMenuReader(s.vllm_url, s.model_api_key, s.vllm_model, s.read_timeout_s, s.menu_max_tokens)
    d1 = D1Client(s.d1_url, s.model_api_key, s.decide_timeout_s)

    # ---- stage 1 (cached) --------------------------------------------------------------
    (out / "read").mkdir(exist_ok=True)
    read_times = []

    async def read_menu(m: dict) -> MenuDoc:
        cache = out / "read" / f"{m['menu_id']}.{prompts.PROMPT_VERSION}.json"
        if cache.exists():
            return MenuDoc.model_validate_json(cache.read_text(encoding="utf-8"))
        jpeg = to_jpeg_bytes(resize_max_side(load_image((out / "menus" / f"{m['menu_id']}.png").read_bytes()), s.menu_max_side))
        t = time.perf_counter()
        doc = MenuDoc.from_llm(await reader.read_menu(jpeg), 0)
        read_times.append(time.perf_counter() - t)
        cache.write_text(doc.model_dump_json(), encoding="utf-8")
        return doc

    sem = asyncio.Semaphore(4)

    async def guarded(m):
        async with sem:
            return await read_menu(m)

    docs = await asyncio.gather(*[guarded(m) for m in menus])
    if read_times:
        print(f"stage 1: {len(read_times)} menus read, mean {sum(read_times) / len(read_times):.1f}s (4 in parallel)")

    scorers = {mid: SiglipScorer(mid) for mid in args.siglip}
    results: dict[str, list[int | None]] = defaultdict(list)
    latency: dict[str, list[float]] = defaultdict(list)
    missing = 0
    n_done = 0

    for m, doc in zip(menus, docs):
        cands = merge.build_candidates([doc])
        ids = [c.id for c in cands]
        cuisine, language = merge.menu_context([doc])
        state = prompts.candidates_state(cands, cuisine, language)
        truth_names = [it["dish_name"] for it in m["items"]]
        for it in m["items"]:
            true_id = match_truth(cands, it["dish_name"])
            if true_id is None:
                missing += 1
                continue
            im = load_image((data / "raw" / "v1" / it["file"]).read_bytes())
            jpeg = to_jpeg_bytes(resize_max_side(im, s.dish_max_side))

            if not args.skip_d1:
                t = time.perf_counter()
                answers = await d1.ask(state, {**prompts.match_questions(cands), **prompts.choice_question(cands)}, jpeg)
                latency["d1 (choice)"].append(time.perf_counter() - t)
                p_choice, _, _ = decision.parse_choice_answer(answers, ids)
                p_match = decision.parse_match_answers(answers, ids)
                results["d1 (choice)"].append(rank_of({k: v for k, v in p_choice.items() if k in ids}, true_id))
                results["d1 (yes/no)"].append(rank_of(p_match, true_id))

            if not args.skip_qwen:
                t = time.perf_counter()
                probs = await reader.judge(jpeg, [(c.id, f"{c.name_english}: {c.description_visual}") for c in cands])
                latency["qwen judge (logprobs)"].append(time.perf_counter() - t)
                results["qwen judge (logprobs)"].append(rank_of(probs, true_id))

            for mid, sc in scorers.items():
                short = mid.split("/")[-1]
                family = "clip" if "clip" in mid.lower() else "siglip"
                t = time.perf_counter()
                feat = sc.image(im)
                for variant, texts in (("name", [c.name_english for c in cands]),
                                       ("name+desc", [f"{c.name_english}, {c.description_visual}" for c in cands])):
                    results[f"{family} {short} [{variant}]"].append(rank_of(sc.scores(feat, texts, ids), true_id))
                # oracle: ground-truth names straight from the menu spec (no stage 1), as in MS2
                oracle_scores = sc.scores(feat, truth_names, truth_names)
                results[f"{family} {short} [oracle names]"].append(rank_of(oracle_scores, it["dish_name"]))
                latency[f"{family} {short} [name]"].append(time.perf_counter() - t)
            n_done += 1
            if n_done % 20 == 0:
                print(f"  {n_done} samples ...")

    # ---- report ------------------------------------------------------------------------
    rows = []
    for name, ranks in results.items():
        n = len(ranks)
        top1 = sum(1 for r in ranks if r == 1) / n
        top3 = sum(1 for r in ranks if r is not None and r <= 3) / n
        mrr = sum(1 / r for r in ranks if r is not None) / n
        lat = sum(latency[name]) / len(latency[name]) if latency.get(name) else None
        rows.append({"decider": name, "n": n, "top1": round(top1, 3), "top3": round(top3, 3), "mrr": round(mrr, 3),
                     "latency_s": round(lat, 2) if lat is not None else None})
    rows.sort(key=lambda r: -r["top1"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = ROOT / "reports" / "v2"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = {"when": stamp, "menus": len(menus), "per_menu": args.per_menu, "samples": n_done,
               "missing_after_stage1": missing, "prompt_version": prompts.PROMPT_VERSION,
               "vlm_model": s.vllm_model, "rows": rows}
    (report_dir / f"decision_comparison_{stamp}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    md = [f"# Decision model comparison ({stamp})", "",
          f"{len(menus)} synthetic menus x {args.per_menu} dishes; {n_done} samples scored; "
          f"{missing} true dishes lost by stage 1 ({s.vllm_model}, prompt {prompts.PROMPT_VERSION}). "
          f"Chance top-1 = {1 / args.per_menu:.2f}.", "",
          "| decider | top-1 | top-3 | MRR | latency s |", "|---|---|---|---|---|"]
    for r in rows:
        latency = r["latency_s"] if r["latency_s"] is not None else ""
        md.append(f"| {r['decider']} | {r['top1']:.3f} | {r['top3']:.3f} | {r['mrr']:.3f} | {latency} |")
    (report_dir / f"decision_comparison_{stamp}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    await d1.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
