"""Unit tests for the v2 shared logic: schemas, merge, decision rules, question builders."""

import json

from dishmatch_core import decision, merge, prompts
from dishmatch_core.schemas import Candidate, MenuDoc, MenuDocLLM


def _menu(idx: int, names: list[tuple[str, str, bool]]) -> MenuDoc:
    doc = MenuDocLLM(menu_language="th", cuisine_hint="Thai",
                     items=[{"name_original": o, "name_english": e, "description_visual": f"looks like {e}",
                             "price": "12,50", "is_food": f} for o, e, f in names])
    return MenuDoc.from_llm(doc, idx)


def test_schema_coerces_price_and_assigns_ids():
    m = _menu(0, [("ผัดไทย", "Pad Thai", True)])
    assert m.items[0].id == "m0-01"
    assert m.items[0].price == 12.5


def test_llm_schema_has_no_ids_and_requires_every_field():
    schema = MenuDocLLM.model_json_schema()
    item = schema["$defs"]["MenuItemLLM"]
    assert "id" not in item["properties"] and "name_original" in item["properties"]
    # a constrained decoder skips optional keys, so the grammar must demand all of them
    assert set(schema["required"]) == set(schema["properties"])
    assert set(item["required"]) == set(item["properties"])
    assert "default" not in item["properties"]["section"]
    json.dumps(schema)  # serializable for the structured-output request
    # Python-side construction still works without the optional keys
    assert MenuDocLLM(items=[{"name_original": "a", "name_english": "a", "description_visual": "a"}]).items[0].is_food
    assert MenuDocLLM(menu_language="EN", items=[]).menu_language == "en"


def test_merge_dedupes_and_drops_drinks():
    menus = [_menu(0, [("Pad Thai", "Pad Thai", True), ("Thai iced tea", "Thai iced tea", False)]),
             _menu(1, [("PAD THAI!", "Pad Thai", True), ("Rad Na", "Rad Na", True)])]
    cands = merge.build_candidates(menus)
    assert [c.id for c in cands] == ["m0-01", "m1-02"]
    assert cands[1].menu_index == 1
    assert merge.menu_context(menus) == ("Thai", "th")


def _cands(n: int) -> list[Candidate]:
    return [Candidate(id=f"m0-{i:02d}", menu_index=0, name_original=f"o{i}", name_english=f"e{i}",
                      description_visual=f"d{i}") for i in range(1, n + 1)]


def test_questions_cover_every_candidate_and_none():
    cands = _cands(3)
    mq = prompts.match_questions(cands)
    assert set(mq) == {"match_m0-01", "match_m0-02", "match_m0-03"}
    cq = prompts.choice_question(cands)["dish"]
    assert set(cq["criteria"]) == {"m0-01", "m0-02", "m0-03", prompts.NONE_OPTION}


def test_rank_and_decide_pick_winner():
    cands = _cands(3)
    answers = {"match_m0-01": {"noul": 0.2}, "match_m0-02": {"noul": 0.9}, "match_m0-03": {"noul": 0.4},
               "dish": {"choice": "m0-02", "confidence": 0.8,
                        "probabilities": {"m0-01": 0.1, "m0-02": 0.8, "m0-03": 0.05, prompts.NONE_OPTION: 0.05}}}
    ids = [c.id for c in cands]
    p_match = decision.parse_match_answers(answers, ids)
    p_choice, choice, conf = decision.parse_choice_answer(answers, ids)
    ranked = decision.rank(cands, p_match, p_choice)
    # ordered by P(choice) (0.8, 0.1, 0.05), not by the looser yes/no P(match) (0.9, 0.2, 0.4)
    assert [r.id for r in ranked] == ["m0-02", "m0-01", "m0-03"] and ranked[0].rank == 1
    d = decision.decide(ranked, p_choice, choice, conf, decision.Thresholds())
    assert d.winner_id == "m0-02" and not d.abstained and d.confidence == 0.8 and d.p_none == 0.05


def test_decide_abstains_on_none_or_low_match():
    cands = _cands(2)
    ids = [c.id for c in cands]
    answers = {"match_m0-01": {"noul": 0.1}, "match_m0-02": {"noul": 0.15},
               "dish": {"choice": prompts.NONE_OPTION, "confidence": 0.7,
                        "probabilities": {"m0-01": 0.2, "m0-02": 0.1, prompts.NONE_OPTION: 0.7}}}
    p_match = decision.parse_match_answers(answers, ids)
    p_choice, choice, conf = decision.parse_choice_answer(answers, ids)
    ranked = decision.rank(cands, p_match, p_choice)
    d = decision.decide(ranked, p_choice, choice, conf, decision.Thresholds())
    assert d.abstained and d.winner_id is None and d.p_none == 0.7
    assert [r.id for r in ranked] == ["m0-01", "m0-02"]  # closest items still ranked, by P(choice)


def test_shortlist_keeps_top_k():
    p = {f"c{i}": i / 20 for i in range(20)}
    assert decision.shortlist(p, 8) == [f"c{i}" for i in range(19, 11, -1)]


def test_missing_answers_are_zero_not_errors():
    cands = _cands(2)
    ids = [c.id for c in cands]
    p_match = decision.parse_match_answers({}, ids)
    p_choice, choice, conf = decision.parse_choice_answer({}, ids)
    assert p_match == {"m0-01": 0.0, "m0-02": 0.0}
    assert p_choice[prompts.NONE_OPTION] == 0.0 and conf == 0.0
