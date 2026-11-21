"""Integration tests: HTTP routes + pipeline + cache + error mapping, with fake model clients.

Each test drives the real FastAPI app (api.main.create_app) through TestClient; only the model
clients are replaced (tests/fakes.py), so routing, validation, preprocessing, the gate, menu
merging, ranking, abstention, caching and the error body are all exercised together.
"""

from __future__ import annotations

import json

from tests.fakes import MENU_A, FakeDecider, FakeReader, FakeScorer
from tests.fakes import make_client as _client
from tests.fakes import match_files as _files
from tests.fakes import png as _png


def test_health_and_version():
    c, _ = _client()
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["mode"] == "remote" and all(h["stages"].values())
    v = c.get("/api/version").json()
    assert v["prompt_version"] and v["thresholds"]["tau_none"] == 1.0 and v["vlm_model"] == "qwen3.5-4b"


def test_match_flow_single_menu():
    c, comps = _client()
    r = c.post("/api/match", files=_files(1), data={"top_k": 3, "explain": "true"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "remote"
    assert [i["id"] for i in body["menus"][0]["items"]] == ["m0-01", "m0-02", "m0-03"]
    assert body["ranking"][0]["id"] == "m0-01" and body["ranking"][0]["rank"] == 1
    assert all(i["id"] != "m0-03" for i in body["ranking"])  # drink excluded
    d = body["decision"]
    assert d["winner_id"] == "m0-01" and not d["abstained"] and d["reason"].startswith("Thin")
    assert set(body["timings_ms"]) >= {"preprocess", "gate", "read", "decide", "explain", "total"}
    # gate asked once per image, decision asked once (single pass)
    assert len(comps.decider.calls) == 3


def test_match_two_menus_dedupes_and_caches():
    reader = FakeReader(docs=[MENU_A, MENU_A])
    c, comps = _client(reader=reader)
    r = c.post("/api/match", files=_files(2))
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["menus"]) == 2
    assert [i["id"] for i in body["ranking"]] == ["m0-01", "m0-02"]  # second menu's duplicates removed
    # same bytes twice -> the second read is served from cache
    assert reader.calls == 1 and any("cache" in w for w in body["warnings"])


def test_gate_rejects_non_menu():
    c, _ = _client(decider=FakeDecider(p_menu=0.1))
    r = c.post("/api/match", files=_files(1))
    assert r.status_code == 422
    body = r.json()
    assert "menu" in body["error"].lower() and body["detail"]["image"] == "menu_images[0]"


def test_abstains_when_none_is_likely():
    c, _ = _client(decider=FakeDecider(none_prob=0.8), TAU_NONE="0.5", TAU_MATCH="0.3")
    r = c.post("/api/match", files=_files(1))
    assert r.status_code == 200
    d = r.json()["decision"]
    assert d["abstained"] and d["winner_id"] is None and d["p_none"] == 0.8
    assert len(r.json()["ranking"]) == 2  # closest items still returned


def test_two_pass_for_many_candidates():
    many = {"menu_language": "en",
            "items": [{"name_original": f"Dish {i}", "name_english": f"Dish {i}" + (" Pad" if i == 7 else ""),
                       "description_visual": f"d{i}"} for i in range(20)]}
    c, comps = _client(reader=FakeReader(docs=[many]))
    r = c.post("/api/match", files=_files(1), data={"top_k": 5})
    assert r.status_code == 200, r.text
    decide_calls = [q for q in comps.decider.calls if any(k.startswith("match_") for k in q) or "dish" in q]
    assert len(decide_calls) == 2 and "dish" not in decide_calls[0] and len(decide_calls[1]["dish"]["criteria"]) == 9
    assert r.json()["decision"]["winner_id"] == "m0-08" and len(r.json()["ranking"]) == 5


def test_bad_image_and_too_many_menus():
    c, _ = _client(MAX_MENU_IMAGES=2)
    r = c.post("/api/match", files=[("dish_image", ("d.txt", b"nope", "text/plain")),
                                    ("menu_images", ("m.png", _png(), "image/png"))])
    assert r.status_code == 400 and "dish_image" in r.json()["error"]
    r = c.post("/api/match", files=_files(3))
    assert r.status_code == 400 and r.json()["detail"]["given"] == 3


def test_reader_down_gives_503():
    c, _ = _client(reader=FakeReader(fail=True))
    r = c.post("/api/match", files=_files(1))
    assert r.status_code == 503 and r.json()["error"]


def test_menu_parse_and_match_text():
    c, _ = _client()
    r = c.post("/api/menu/parse", files=[("menu_images", ("m.png", _png(), "image/png"))])
    assert r.status_code == 200 and r.json()["menus"][0]["items"][0]["name_english"] == "Pad Thai"
    r = c.post("/api/match/text", files=[("dish_image", ("d.png", _png(), "image/png"))],
               data={"dish_names": "Pad See Ew, Green curry"})
    assert r.status_code == 200 and r.json()["ranking"][0]["name_english"] == "Pad See Ew"


def test_qwen_judge_mode_uses_one_model():
    reader = FakeReader()
    c, comps = _client(reader=reader, DECISION_MODEL="qwen")
    r = c.post("/api/match", files=_files(1), data={"top_k": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"]["winner_id"] == "m0-01" and not body["decision"]["abstained"]
    assert body["ranking"][0]["p_choice"] == 0.8 and body["versions"]["decision_model"].endswith("judge)")
    assert comps.decider.calls == []            # d1 never called
    assert reader.judge_calls == 3              # 2 gates + 1 decision
    assert c.get("/health").json()["stages"]["decide"] is True


def test_qwen_judge_mode_groups_many_candidates():
    many = {"menu_language": "en",
            "items": [{"name_original": f"Dish {i}", "name_english": f"Dish {i}" + (" Pad" if i == 25 else ""),
                       "description_visual": f"d{i}"} for i in range(30)]}
    reader = FakeReader(docs=[many])
    c, _ = _client(reader=reader, DECISION_MODEL="qwen")
    r = c.post("/api/match", files=_files(1), data={"top_k": 5})
    assert r.status_code == 200, r.text
    assert r.json()["decision"]["winner_id"] == "m0-26"
    assert reader.judge_calls == 2 + 2 + 1      # gates, two groups of <=19, final over the shortlist


def test_siglip_mode_gate_and_match():
    scorer = FakeScorer()
    c, comps = _client(scorer=scorer, DECISION_MODEL="siglip")
    r = c.post("/api/match", files=_files(1), data={"top_k": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"]["winner_id"] == "m0-01" and not body["decision"]["abstained"]
    assert body["ranking"][0]["p_match"] == 0.95 and body["ranking"][0]["p_choice"] == 0.8
    assert abs(body["decision"]["p_none"] - 0.05) < 1e-9
    assert body["versions"]["decision_model"].startswith("google/siglip2")
    assert comps.decider.calls == []                       # d1 never called
    assert len(scorer.calls) == 3                          # 2 gates + 1 match
    assert scorer.calls[-1][0].startswith("a photo of pad thai, thin rice noodles")   # lowercase name + description
    assert c.get("/health").json()["stages"]["decide"] is True


def test_siglip_mode_abstains_when_nothing_matches():
    c, _ = _client(scorer=FakeScorer(fav_match=0.1, other_match=0.02), DECISION_MODEL="siglip", TAU_NONE="0.5", TAU_MATCH="0.3")
    r = c.post("/api/match", files=_files(1))
    assert r.status_code == 200
    d = r.json()["decision"]
    assert d["abstained"] and d["winner_id"] is None and abs(d["p_none"] - 0.9) < 1e-9
    assert len(r.json()["ranking"]) == 2                   # closest items still returned


def test_siglip_mode_gate_rejects_non_menu():
    c, _ = _client(scorer=FakeScorer(p_menu=0.2), DECISION_MODEL="siglip")
    r = c.post("/api/match", files=_files(1))
    assert r.status_code == 422 and r.json()["detail"]["image"] == "menu_images[0]"


def test_openapi_lists_contract_models():
    c, _ = _client()
    spec = c.get("/openapi.json").json()
    for name in ("MatchResponse", "MenuDoc", "RankedItem", "Decision", "ErrorBody", "HealthResponse"):
        assert name in spec["components"]["schemas"], name
    json.dumps(spec)


def test_request_and_match_logs_are_structured_json(monkeypatch, capsys):
    """LOG_FORMAT=json: one JSON line per request (Cloud Logging jsonPayload), health probes skipped."""
    import json as _json
    import logging as _logging

    from dishmatch_core.logging_utils import setup_logging

    monkeypatch.setenv("LOG_FORMAT", "json")
    setup_logging("api-service")
    client, _ = _client()
    client.get("/health")
    client.get("/api/version")
    lines = [_json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith("{")]
    req = [l for l in lines if l.get("event") == "request"]
    assert [r["path"] for r in req] == ["/api/version"]
    assert req[0]["status"] == 200 and req[0]["severity"] == "INFO" and req[0]["latency_ms"] >= 0
    monkeypatch.setenv("LOG_FORMAT", "text")
    setup_logging("api-service")
    _logging.getLogger().handlers[0].flush()


# --- v0.3.0: request ids, one error shape, per-model health ---------------------------------------

def test_request_id_header_is_set_and_reused():
    c, _ = _client()
    r = c.get("/api/version")
    assert r.status_code == 200
    assert r.headers["X-Request-Id"].startswith("r_")
    r2 = c.get("/api/version", headers={"X-Request-Id": "r_test1234"})
    assert r2.headers["X-Request-Id"] == "r_test1234"


def test_validation_error_uses_the_error_body():
    c, _ = _client()
    r = c.post("/api/match", files=[("dish_image", ("d.png", _png(), "image/png"))])   # no menu_images
    assert r.status_code == 400
    body = r.json()
    assert body["error"].startswith("menu_images")
    assert body["detail"]["field"] == "menu_images"
    assert body["request_id"] == r.headers["X-Request-Id"]


def test_health_reports_each_model():
    c, _ = _client(scorer=FakeScorer(), DECISION_MODEL="siglip")
    body = c.get("/health").json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {"reader", "scorer"}
    assert body["models"]["scorer"] == {"ready": True, "state": "ready", "model": body["models"]["scorer"]["model"]}


def test_match_response_carries_the_request_id():
    c, _ = _client(scorer=FakeScorer(), DECISION_MODEL="siglip")
    r = c.post("/api/match/text", files=[("dish_image", ("d.png", _png(), "image/png"))],
               data={"dish_names": "Pad See Ew, Green curry"}, headers={"X-Request-Id": "r_abc"})
    assert r.status_code == 200, r.text
    assert r.json()["request_id"] == "r_abc"
