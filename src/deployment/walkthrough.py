"""Run the pipeline stage by stage against the model server and print every prompt and raw output.

    cd src/api-service && uv run python ../deployment/walkthrough.py [--dish PATH] [--menu PATH ...] [--out FILE]

Defaults to the sample images in docs/samples/ and writes the full trace as JSON (default
data/walkthrough/walkthrough_<timestamp>.json). Needs reachable model services (VLLM_URL, SCORER_URL and
MODEL_API_KEY in the repo's .env, e.g. src/model-server/docker-compose.yml on a GPU machine).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "api-service"))


def load_env() -> None:
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.split("#")[0].strip())
    # outside docker the tunnel is on localhost, not host.docker.internal
    for k in ("VLLM_URL", "D1_URL", "SCORER_URL"):
        if "host.docker.internal" in os.environ.get(k, ""):
            os.environ[k] = os.environ[k].replace("host.docker.internal", "localhost")


def hr(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


async def main() -> int:
    load_env()
    from api.clients.d1 import D1Client
    from api.clients.vllm import VllmMenuReader
    from api.config import Settings
    from dishmatch_core import decision, merge, prompts
    from dishmatch_core.preprocess import load_image, resize_max_side, to_jpeg_bytes
    from dishmatch_core.schemas import MenuDoc, MenuDocLLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--dish", default=str(ROOT / "docs/samples/dish_photo.jpg"))
    ap.add_argument("--menu", nargs="+", default=[str(ROOT / "docs/samples/menu_photo.png")])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    s = Settings()
    reader = VllmMenuReader(s.vllm_url, s.model_api_key, s.vllm_model, s.read_timeout_s, s.menu_max_tokens)
    d1 = D1Client(s.d1_url, s.model_api_key, s.decide_timeout_s)
    trace: dict = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "settings": {
        "vllm_model": s.vllm_model, "decision_model": s.decision_model_name, "prompt_version": prompts.PROMPT_VERSION,
        "tau_none": s.tau_none, "tau_match": s.tau_match, "gate_menu_min": s.gate_menu_min, "gate_food_min": s.gate_food_min}}

    dish = to_jpeg_bytes(resize_max_side(load_image(Path(args.dish).read_bytes()), s.dish_max_side))
    menus = [to_jpeg_bytes(resize_max_side(load_image(Path(m).read_bytes()), s.menu_max_side)) for m in args.menu]
    print(f"dish: {args.dish} ({len(dish)} bytes after resize)  menus: {len(menus)}")

    # ---- stage 0 ----------------------------------------------------------------------------
    use_siglip = s.decision_model == "siglip"
    if use_siglip:
        from api.clients.scorer import ScorerClient
        scorer = ScorerClient(s.scorer_url, s.model_api_key, s.decide_timeout_s)
        hr("STAGE 0  gate (SigLIP 2 scorer)  one call per image, three prompts, softmax")
        print("prompts       :", json.dumps(prompts.SCORER_GATE_PROMPTS))
        t = time.perf_counter()
        gate = await asyncio.gather(scorer.score(dish, prompts.SCORER_GATE_PROMPTS),
                                    *[scorer.score(m, prompts.SCORER_GATE_PROMPTS) for m in menus])
        print(f"dish  p(menu, food, other) = {[round(x, 3) for x in gate[0]['p_choice']]}")
        for i, g in enumerate(gate[1:]):
            print(f"menu{i} p(menu, food, other) = {[round(x, 3) for x in g['p_choice']]}")
        print(f"({time.perf_counter() - t:.2f}s)")
        trace["stage0"] = {"prompts": prompts.SCORER_GATE_PROMPTS, "answers": gate}
    else:
        hr("STAGE 0  gate (d1-2B)  one call per image, state=None, media=the image")
        qd, qm = prompts.gate_question("dish"), prompts.gate_question("menu")
        print("dish question :", json.dumps(qd))
        print("menu question :", json.dumps(qm))
        t = time.perf_counter()
        gate = await asyncio.gather(d1.ask(None, qd, dish), *[d1.ask(None, qm, m) for m in menus])
        print(f"raw answers   : {json.dumps(gate)}   ({time.perf_counter() - t:.2f}s)")
        trace["stage0"] = {"questions": {"dish": qd, "menu": qm}, "answers": gate}

    # ---- stage 1 ----------------------------------------------------------------------------
    hr("STAGE 1  menu reading (Qwen3.5-4B via vLLM)  one call per menu image, JSON-schema constrained")
    print("system prompt :\n" + prompts.MENU_SYSTEM_PROMPT)
    print("\nuser turn     : [menu image as data URL] + " + repr(prompts.MENU_USER_PROMPT))
    print("\nresponse_format: json_schema = MenuDocLLM.model_json_schema()  (keys: "
          + ", ".join(MenuDocLLM.model_json_schema()["properties"]) + "; item keys: "
          + ", ".join(MenuDocLLM.model_json_schema()["$defs"]["MenuItemLLM"]["properties"]) + ")")
    print(f"generation    : temperature=0, max_tokens={s.menu_max_tokens}, enable_thinking=False")
    docs: list[MenuDoc] = []
    trace["stage1"] = {"system_prompt": prompts.MENU_SYSTEM_PROMPT, "user_prompt": prompts.MENU_USER_PROMPT, "menus": []}
    for i, m in enumerate(menus):
        t = time.perf_counter()
        raw = await reader._structured(prompts.MENU_SYSTEM_PROMPT, prompts.MENU_USER_PROMPT, m,
                                       MenuDocLLM.model_json_schema(), "MenuDoc", s.menu_max_tokens)
        dt = time.perf_counter() - t
        doc = MenuDoc.from_llm(MenuDocLLM.model_validate_json(raw), i)
        usage = getattr(reader, "last_usage", {})
        print(f"\n--- menu {i}: raw model output ({len(raw)} chars, {dt:.1f}s, prompt {usage.get('prompt_tokens')} tokens, "
              f"completion {usage.get('completion_tokens')} tokens) ---\n{raw}")
        print(f"--- parsed: language={doc.menu_language} currency={doc.currency} "
              f"cuisine={doc.cuisine_hint} items={len(doc.items)}")
        for it in doc.items:
            kind = "food " if it.is_food else "drink"
            print(f"   {it.id} {kind} {it.name_original!r} -> {it.name_english!r} | "
                  f"{it.price} {it.currency or ''} | {it.description_visual}")
        docs.append(doc)
        trace["stage1"]["menus"].append({"raw": raw, "seconds": round(dt, 2), "parsed": doc.model_dump()})

    # ---- merge --------------------------------------------------------------------------------
    hr("MERGE  food items from all menus, deduplicated by normalized original name")
    cands = merge.build_candidates(docs)
    cuisine, language = merge.menu_context(docs)
    print(f"{len(cands)} candidates: {[c.id for c in cands]}   cuisine_hint={cuisine!r} menu_language={language!r}")
    trace["merge"] = {"candidate_ids": [c.id for c in cands], "cuisine_hint": cuisine, "menu_language": language}

    # ---- stage 2 ----------------------------------------------------------------------------
    ids = [c.id for c in cands]
    state = prompts.candidates_state(cands, cuisine, language)
    single = len(cands) <= decision.SINGLE_PASS_MAX
    if use_siglip:
        hr("STAGE 2  match (SigLIP 2 scorer)  dish photo vs one text per candidate, one call")
        texts = [prompts.scorer_text(c, s.scorer_text) for c in cands]
        for cid, text in zip(ids, texts):
            print(f"  {cid}: {text}")
        t = time.perf_counter()
        res = await scorer.score(dish, texts)
        dt = time.perf_counter() - t
        print(f"\nscale={res['scale']:.2f} bias={res['bias']:.2f}   ({dt:.2f}s, server {res['timing_ms']} ms)")
        print("cosine / p_match=sigmoid(scale*cos+bias) / p_choice=softmax(scale*cos):")
        for cid, co, pm, pc in zip(ids, res["cosine"], res["p_match"], res["p_choice"]):
            print(f"  {cid}: cos={co:.4f}  p_match={pm:.3f}  p_choice={pc:.3f}")
        p_match = dict(zip(ids, res["p_match"]))
        p_choice = dict(zip(ids, res["p_choice"]))
        choice = max(p_choice, key=p_choice.get)
        conf = p_choice[choice]
        p_choice[prompts.NONE_OPTION] = max(0.0, 1.0 - max(p_match.values()))
        trace["stage2"] = {"texts": texts, "result": res, "seconds": round(dt, 2)}
    elif single:
        hr("STAGE 2  score + decide (d1-2B)  state = candidates JSON, media = dish photo, questions below")
        print("state         :\n" + json.dumps(state, ensure_ascii=False, indent=1)[:2500])
        questions = {**prompts.match_questions(cands), **prompts.choice_question(cands)}
        print(f"\nquestions ({len(questions)}; single pass because {len(cands)} <= {decision.SINGLE_PASS_MAX}):")
        for k, v in questions.items():
            print("  ", k, ":", json.dumps(v, ensure_ascii=False)[:160])
        t = time.perf_counter()
        answers = await d1.ask(state, questions, dish)
        dt = time.perf_counter() - t
        print(f"\nraw answers ({dt:.2f}s):\n" + json.dumps(answers, ensure_ascii=False, indent=1))
        p_match = decision.parse_match_answers(answers, ids)
        p_choice, choice, conf = decision.parse_choice_answer(answers, ids)
        trace["stage2"] = {"state": state, "questions": questions, "answers": answers, "seconds": round(dt, 2)}
    else:
        q1 = prompts.match_questions(cands)
        t = time.perf_counter()
        a1 = await d1.ask(state, q1, dish)
        p_match = decision.parse_match_answers(a1, ids)
        short_ids = decision.shortlist(p_match, decision.SHORTLIST_SIZE)
        short = [c for c in cands if c.id in short_ids]
        q2 = prompts.choice_question(short)
        a2 = await d1.ask(prompts.candidates_state(short, cuisine, language), q2, dish)
        dt = time.perf_counter() - t
        p_choice, choice, conf = decision.parse_choice_answer(a2, [c.id for c in short])
        for cid in ids:
            p_choice.setdefault(cid, 0.0)
        print(f"two passes ({dt:.2f}s): pass 1 {len(q1)} yes/no over all, shortlist {short_ids}; "
              "pass 2 choice over the shortlist")
        print("raw pass 1:", json.dumps(a1)[:1500])
        print("raw pass 2:", json.dumps(a2, indent=1))
        trace["stage2"] = {"state": state, "pass1": {"questions": q1, "answers": a1},
                           "pass2": {"questions": q2, "answers": a2}, "seconds": round(dt, 2)}

    ranked = decision.rank(cands, p_match, p_choice)
    verdict = decision.decide(ranked, p_choice, choice, conf, decision.Thresholds(s.tau_none, s.tau_match))
    print("\nranking (sorted by P(choice), tie-break P(match)):")
    for r in ranked:
        flag = " <= winner" if r.id == verdict.winner_id else ""
        print(f"  {r.rank:2d}. {r.name_english:45s} P(match)={r.p_match:.3f}  P(choice)={r.p_choice:.3f}{flag}")
    print(f"P(none of these)={p_choice.get(prompts.NONE_OPTION, 0):.3f}  choice={choice}  confidence={conf:.3f}")
    rule = "P(none)=1-max P(match); " if use_siglip else ""
    print(f"decision rule : winner=argmax P(choice); {rule}abstain if P(none)>{s.tau_none} or P(match_winner)<{s.tau_match}")
    print(f"decision      : {verdict.model_dump()}")
    trace["ranking"] = [r.model_dump() for r in ranked]
    trace["decision"] = verdict.model_dump()

    # ---- explanation ------------------------------------------------------------------------
    hr("EXPLANATION (Qwen3.5-4B)  optional, after the decision; never changes it")
    if verdict.winner_id:
        by_id = {c.id: c for c in cands}
        winner = by_id[verdict.winner_id]
        runner = next((by_id[r.id] for r in ranked if r.id != winner.id), None)
        up = prompts.explain_user_prompt(winner, runner)
        print("system prompt :", prompts.EXPLAIN_SYSTEM_PROMPT)
        print("user turn     : [dish image] + " + up)
        t = time.perf_counter()
        raw = (await reader.explain(dish, up)).reason
        usage = getattr(reader, "last_usage", {})
        print(f"output        : {raw}   ({time.perf_counter() - t:.2f}s, completion {usage.get('completion_tokens')} tokens)")
        trace["explanation"] = {"user_prompt": up, "output": raw}
    else:
        print("abstained: no explanation requested")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else ROOT / "data" / "walkthrough" / f"walkthrough_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nfull trace written to {out}")
    await d1.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
