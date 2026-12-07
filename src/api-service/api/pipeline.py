"""The online flow: preprocess -> gate -> read menus -> merge -> decide -> explain -> response."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from api.cache import LRU
from api.clients import DecisionClient, MenuReader, Scorer
from api.config import Settings
from api.errors import BadInput, GateRejected, NothingToMatch
from dishmatch_core import decision, merge, prompts
from dishmatch_core.preprocess import BadImage, load_image, resize_max_side, sha256_hex, to_jpeg_bytes
from dishmatch_core.schemas import Candidate, Decision, GateResult, MatchResponse, MenuDoc, MenuDocLLM

log = logging.getLogger("api.pipeline")


@dataclass
class Components:
    settings: Settings
    reader: MenuReader
    decider: DecisionClient | None = None   # d1-server, experiments only
    scorer: Scorer | None = None            # SigLIP scorer service, the default decider
    menu_cache: LRU[MenuDocLLM] = field(default_factory=lambda: LRU(256))
    model_card: dict = field(default_factory=dict)

    @property
    def thresholds(self) -> decision.Thresholds:
        s = self.settings
        return decision.Thresholds(s.tau_none, s.tau_match, s.conf_high, s.conf_medium)

    @property
    def use_qwen_judge(self) -> bool:
        return self.settings.decision_model == "qwen"

    @property
    def use_siglip(self) -> bool:
        return self.settings.decision_model == "siglip"

    def versions(self) -> dict[str, str]:
        s = self.settings
        if self.use_siglip:
            decider = f"{s.scorer_model_name} ({s.scorer_text})"
        elif self.use_qwen_judge:
            decider = f"{s.vllm_model} (log-probability judge)"
        else:
            decider = s.decision_model_name
        out = {"mode": s.model_backend, "vlm_model": s.vllm_model, "decision_model": decider,
               "prompt_version": prompts.PROMPT_VERSION, "data_version": s.data_version, "model_version": s.model_version}
        # the fine-tuned model actually loaded by the scorer, as its /health reports it (set once
        # the scorer has answered a health check; the app polls /health before the first match)
        info = getattr(self.scorer, "info", None) or {}
        if info.get("model_id"):
            out["scorer_model"] = str(info["model_id"])
        return out


class _Timer:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.marks: dict[str, int] = {}

    def lap(self, name: str, start: float) -> None:
        self.marks[name] = self.marks.get(name, 0) + int((time.perf_counter() - start) * 1000)

    def total(self) -> dict[str, int]:
        self.marks["total"] = int((time.perf_counter() - self.t0) * 1000)
        return self.marks


def _prep(data: bytes, what: str, max_side: int, max_bytes: int) -> bytes:
    if len(data) > max_bytes:
        raise BadInput(f"{what}: file larger than {max_bytes // (1024 * 1024)} MB", {"image": what})
    try:
        im = load_image(data, what)
    except BadImage as exc:
        raise BadInput(str(exc), {"image": what}) from exc
    return to_jpeg_bytes(resize_max_side(im, max_side))


async def _gate_probs(c: Components, dish: bytes, menus: list[bytes]) -> tuple[float, list[float]]:
    """P(dish photo is food) and P(menu photo is a menu) per image, from whichever decider is configured."""
    if c.use_siglip:
        # three-way softmax over "menu" / "food" / "something else" prompts
        results = await asyncio.gather(c.scorer.score(dish, prompts.SCORER_GATE_PROMPTS),
                                       *[c.scorer.score(m, prompts.SCORER_GATE_PROMPTS) for m in menus])
        return results[0]["p_choice"][1], [r["p_choice"][0] for r in results[1:]]
    if c.use_qwen_judge:
        answers = await asyncio.gather(
            c.reader.judge(dish, prompts.GATE_OPTIONS["dish"]),
            *[c.reader.judge(m, prompts.GATE_OPTIONS["menu"]) for m in menus],
        )
        return answers[0].get("yes", 0.0), [a.get("yes", 0.0) for a in answers[1:]]
    answers = await asyncio.gather(
        c.decider.ask(None, prompts.gate_question("dish"), dish),
        *[c.decider.ask(None, prompts.gate_question("menu"), m) for m in menus],
    )
    p_food = decision._prob((answers[0].get("is_food") or {}).get("noul", 0.0))
    return p_food, [decision._prob((a.get("is_menu") or {}).get("noul", 0.0)) for a in answers[1:]]


async def _gate(c: Components, dish: bytes, menus: list[bytes]) -> list[GateResult]:
    s = c.settings
    results: list[GateResult] = []
    p_food, p_menus = await _gate_probs(c, dish, menus)
    results.append(GateResult(image="dish_image", p_food=p_food, passed=p_food >= s.gate_food_min))
    for i, p_menu in enumerate(p_menus):
        results.append(GateResult(image=f"menu_images[{i}]", p_menu=p_menu, passed=p_menu >= s.gate_menu_min))
    failed = [r for r in results if not r.passed]
    if failed:
        r = failed[0]
        if r.image == "dish_image":
            msg = "The dish photo doesn't look like food"
        else:
            n = int(r.image[len("menu_images["):-1]) + 1
            msg = f"Photo {n} doesn't look like a menu"
        raise GateRejected(msg, {"stage": "gate", "image": r.image, "p_menu": r.p_menu, "p_food": r.p_food,
                                 "gates": [g.model_dump() for g in results]})
    return results


async def _read_menu(c: Components, jpeg: bytes) -> tuple[MenuDocLLM, bool]:
    key = f"{sha256_hex(jpeg)}:{prompts.PROMPT_VERSION}:{c.settings.vllm_model}"
    cached = c.menu_cache.get(key)
    if cached is not None:
        return cached, True
    doc = await c.reader.read_menu(jpeg)
    c.menu_cache.put(key, doc)
    return doc, False


JUDGE_GROUP = 19  # options per judge call: 20 letters minus the "none of these" option


async def _decide_qwen(c: Components, dish: bytes, cands: list[Candidate]):
    """Stage 2 with the VLM judge. One call for up to 19 candidates; larger lists are judged in
    groups, the best 8 overall compete in a final call. Returns (p_match, p_choice, choice, conf)."""
    ids = [x.id for x in cands]

    async def round_(group: list[Candidate]) -> dict[str, float]:
        opts = [(x.id, f"{x.name_english}: {x.description_visual}") for x in group]
        opts.append((prompts.NONE_OPTION, prompts.NONE_TEXT))
        return await c.reader.judge(dish, opts)

    if len(cands) <= JUDGE_GROUP:
        probs = await round_(cands)
    else:
        groups = [cands[i:i + JUDGE_GROUP] for i in range(0, len(cands), JUDGE_GROUP)]
        rounds = await asyncio.gather(*[round_(g) for g in groups])
        first = {k: v for r in rounds for k, v in r.items() if k != prompts.NONE_OPTION}
        short_ids = decision.shortlist(first, decision.SHORTLIST_SIZE)
        final = await round_([x for x in cands if x.id in short_ids])
        probs = {**{k: 0.0 for k in ids}, **final}
        # candidates outside the shortlist keep their group probability for ordering only
        p_match = {k: first.get(k, 0.0) for k in ids}
        for k in short_ids:
            p_match[k] = final.get(k, 0.0)
        choice = max(probs, key=probs.get)
        return p_match, probs, choice, probs[choice]
    for k in ids:
        probs.setdefault(k, 0.0)
    probs.setdefault(prompts.NONE_OPTION, 0.0)
    choice = max(probs, key=probs.get)
    p_match = {k: probs[k] for k in ids}
    return p_match, probs, choice, probs[choice]


async def _decide_siglip(c: Components, dish: bytes, cands: list[Candidate]):
    """Stage 2 with the SigLIP scorer: one call, every candidate scored at once.

    p_match = the model's sigmoid match probability per item (used for abstention);
    p_choice = softmax over the items (ranking and confidence); the "none" probability is
    reported as 1 - max(p_match): how likely it is that nothing on the menu matches.
    """
    ids = [x.id for x in cands]
    res = await c.scorer.score(dish, [prompts.scorer_text(x, c.settings.scorer_text) for x in cands])
    p_match = {cid: decision._prob(p) for cid, p in zip(ids, res["p_match"])}
    p_choice = {cid: decision._prob(p) for cid, p in zip(ids, res["p_choice"])}
    choice = max(p_choice, key=p_choice.get)
    p_choice[prompts.NONE_OPTION] = max(0.0, 1.0 - max(p_match.values()))
    return p_match, p_choice, choice, p_choice[choice]


async def _decide(c: Components, dish: bytes, cands: list[Candidate], cuisine: str | None, language: str | None):
    """Stage 2. Returns (p_match, p_choice, choice, confidence)."""
    if c.use_siglip:
        return await _decide_siglip(c, dish, cands)
    if c.use_qwen_judge:
        return await _decide_qwen(c, dish, cands)
    ids = [x.id for x in cands]
    state = prompts.candidates_state(cands, cuisine, language)
    if len(cands) <= decision.SINGLE_PASS_MAX:
        answers = await c.decider.ask(state, {**prompts.match_questions(cands), **prompts.choice_question(cands)}, dish)
        p_match = decision.parse_match_answers(answers, ids)
        p_choice, choice, conf = decision.parse_choice_answer(answers, ids)
        return p_match, p_choice, choice, conf
    # two passes: every candidate gets a match probability, the shortlist competes in the choice
    answers = await c.decider.ask(state, prompts.match_questions(cands), dish)
    p_match = decision.parse_match_answers(answers, ids)
    short_ids = decision.shortlist(p_match, decision.SHORTLIST_SIZE)
    short = [x for x in cands if x.id in short_ids]
    answers2 = await c.decider.ask(prompts.candidates_state(short, cuisine, language), prompts.choice_question(short), dish)
    p_choice, choice, conf = decision.parse_choice_answer(answers2, [x.id for x in short])
    for cid in ids:
        p_choice.setdefault(cid, 0.0)
    return p_match, p_choice, choice, conf


async def orchestrate(c: Components, dish_bytes: bytes, menu_bytes: list[bytes], top_k: int | None,
                      explain: bool | None) -> MatchResponse:
    s = c.settings
    top_k = top_k or s.top_k
    explain = s.explain_default if explain is None else explain
    if not menu_bytes:
        raise BadInput("at least one menu image is required", {"field": "menu_images"})
    if len(menu_bytes) > s.max_menu_images:
        raise BadInput(f"at most {s.max_menu_images} menu images", {"field": "menu_images", "given": len(menu_bytes)})
    timer = _Timer()
    warnings: list[str] = []

    t = time.perf_counter()
    dish = _prep(dish_bytes, "dish_image", s.dish_max_side, s.max_image_bytes)
    menus = [_prep(m, f"menu_images[{i}]", s.menu_max_side, s.max_image_bytes) for i, m in enumerate(menu_bytes)]
    timer.lap("preprocess", t)

    t = time.perf_counter()
    if s.gate_enabled:
        await _gate(c, dish, menus)
    timer.lap("gate", t)

    t = time.perf_counter()
    results = await asyncio.gather(*[_read_menu(c, m) for m in menus], return_exceptions=True)
    docs: list[MenuDoc] = []
    failures = []
    for i, r in enumerate(results):
        if isinstance(r, BaseException):
            failures.append((i, r))
            warnings.append(f"menu_images[{i}] could not be read: {getattr(r, 'message', str(r))}")
            continue
        doc, hit = r
        docs.append(MenuDoc.from_llm(doc, i))
        if hit:
            warnings.append(f"menu_images[{i}] served from cache")
    if not docs:
        raise failures[0][1]
    timer.lap("read", t)

    cands = merge.build_candidates(docs)
    if not cands:
        raise NothingToMatch("No dish items could be read from the menu photos",
                             {"stage": "read", "menus": [d.model_dump() for d in docs]})
    cuisine, language = merge.menu_context(docs)

    t = time.perf_counter()
    p_match, p_choice, choice, conf = await _decide(c, dish, cands, cuisine, language)
    ranked = decision.rank(cands, p_match, p_choice)
    verdict: Decision = decision.decide(ranked, p_choice, choice, conf, c.thresholds)
    timer.lap("decide", t)

    t = time.perf_counter()
    if explain and not verdict.abstained and verdict.winner_id:
        by_id = {x.id: x for x in cands}
        winner = by_id[verdict.winner_id]
        runner = next((by_id[r.id] for r in ranked if r.id != winner.id), None)
        try:
            verdict.reason = (await c.reader.explain(dish, prompts.explain_user_prompt(winner, runner))).reason
        except Exception as exc:  # noqa: BLE001 - explanation is optional
            warnings.append(f"explanation unavailable: {getattr(exc, 'message', str(exc))}")
    timer.lap("explain", t)

    return MatchResponse(mode=s.model_backend, menus=docs, ranking=ranked[:top_k], decision=verdict,
                         timings_ms=timer.total(), versions=c.versions(), warnings=warnings)


async def parse_only(c: Components, menu_bytes: list[bytes]) -> list[MenuDoc]:
    s = c.settings
    if not menu_bytes or len(menu_bytes) > s.max_menu_images:
        raise BadInput(f"between 1 and {s.max_menu_images} menu images", {"field": "menu_images"})
    menus = [_prep(m, f"menu_images[{i}]", s.menu_max_side, s.max_image_bytes) for i, m in enumerate(menu_bytes)]
    results = await asyncio.gather(*[_read_menu(c, m) for m in menus])
    return [MenuDoc.from_llm(doc, i) for i, (doc, _) in enumerate(results)]


async def match_text(c: Components, dish_bytes: bytes, names: list[str], top_k: int | None) -> MatchResponse:
    """Stage 2 on typed names (no menu reading): useful for tests and the frontend."""
    s = c.settings
    dish = _prep(dish_bytes, "dish_image", s.dish_max_side, s.max_image_bytes)
    doc = MenuDocLLM(items=[{"name_original": n, "name_english": n, "description_visual": n} for n in names])
    menu = MenuDoc.from_llm(doc, 0)
    cands = merge.build_candidates([menu])
    if not cands:
        raise BadInput("dish_names must contain at least one name", {"field": "dish_names"})
    timer = _Timer()
    t = time.perf_counter()
    p_match, p_choice, choice, conf = await _decide(c, dish, cands, None, None)
    ranked = decision.rank(cands, p_match, p_choice)
    verdict = decision.decide(ranked, p_choice, choice, conf, c.thresholds)
    timer.lap("decide", t)
    return MatchResponse(mode=s.model_backend, menus=[menu], ranking=ranked[:(top_k or s.top_k)], decision=verdict,
                         timings_ms=timer.total(), versions=c.versions())
