"""API contract tests with fake model clients (no network, no weights)."""

from __future__ import annotations

import io
import json
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from api.config import Settings
from api.main import create_app
from api.pipeline import Components
from dishmatch_core.prompts import NONE_OPTION
from dishmatch_core.schemas import Explanation, MenuDocLLM

MENU_A = {"menu_language": "th", "currency": "THB", "cuisine_hint": "Thai",
          "items": [{"section": "Noodles", "name_original": "ผัดไทย", "name_english": "Pad Thai",
                     "description_visual": "thin rice noodles with shrimp and peanuts", "price": 120},
                    {"section": "Noodles", "name_original": "ราดหน้า", "name_english": "Rad Na",
                     "description_visual": "wide noodles under brown gravy", "price": 110},
                    {"section": "Drinks", "name_original": "ชาเย็น", "name_english": "Thai iced tea",
                     "description_visual": "orange iced tea", "price": 50, "is_food": False}]}


class FakeReader:
    name = "fake-reader"

    def __init__(self, docs: list[dict] | None = None, fail=False):
        self.docs = docs or [MENU_A]
        self.calls = 0
        self.fail = fail

    async def read_menu(self, jpeg: bytes) -> MenuDocLLM:
        self.calls += 1
        if self.fail:
            from api.errors import ModelUnavailable
            raise ModelUnavailable("reader down")
        return MenuDocLLM.model_validate(self.docs[(self.calls - 1) % len(self.docs)])

    async def explain(self, jpeg: bytes, user_prompt: str) -> Explanation:
        return Explanation(reason="Thin noodles with peanuts, not gravy.")

    async def judge(self, jpeg: bytes, candidates: list[tuple[str, str]]) -> dict[str, float]:
        """Gate: yes. Candidates: 0.8 to the option whose text contains 'Pad', the rest shared."""
        self.judge_calls = getattr(self, "judge_calls", 0) + 1
        ids = [cid for cid, _ in candidates]
        if ids == ["yes", "no"]:
            return {"yes": 0.97, "no": 0.03}
        fav = next((cid for cid, text in candidates if "Pad" in text), ids[0])
        rest = 0.2 / max(1, len(ids) - 1)
        return {cid: (0.8 if cid == fav else rest) for cid in ids}

    async def healthy(self) -> bool:
        return True


class FakeDecider:
    """Answers gate questions yes, prefers the candidate whose english name contains 'Pad'."""

    name = "fake-d1"

    def __init__(self, p_food=0.95, p_menu=0.9, none_prob=0.05):
        self.p_food, self.p_menu, self.none_prob = p_food, p_menu, none_prob
        self.calls: list[dict] = []

    async def ask(self, state: Any, questions: dict[str, dict], jpeg: bytes | None, set_size: int = 16) -> dict[str, Any]:
        self.calls.append(questions)
        out: dict[str, Any] = {}
        if "is_food" in questions:
            out["is_food"] = {"noul": self.p_food}
        if "is_menu" in questions:
            out["is_menu"] = {"noul": self.p_menu}
        match_ids = [q[len("match_"):] for q in questions if q.startswith("match_")]
        items = {i["id"]: i for i in (state or {}).get("items", [])} if isinstance(state, dict) else {}
        for cid in match_ids:
            out[f"match_{cid}"] = {"noul": 0.9 if "Pad" in items.get(cid, {}).get("name_english", "") else 0.2}
        if "dish" in questions:
            crit = questions["dish"]["criteria"]
            ids = [k for k in crit if k != NONE_OPTION]
            fav = next((k for k in ids if "Pad" in crit[k]), ids[0])
            rest = (1.0 - self.none_prob - 0.7) / max(1, len(ids) - 1)
            probs = {k: (0.7 if k == fav else rest) for k in ids}
            probs[NONE_OPTION] = self.none_prob
            out["dish"] = {"choice": max(probs, key=probs.get), "confidence": max(probs.values()), "probabilities": probs}
        return out

    async def healthy(self) -> bool:
        return True


class FakeScorer:
    """SigLIP-like: gate calls (3 prompts) favour food for the first image, menu for the rest;
    candidate calls give the text containing 'pad' a high sigmoid and the top softmax."""

    name = "fake-scorer"

    def __init__(self, p_menu=0.9, p_food=0.9, fav_match=0.95, other_match=0.05):
        self.p_menu, self.p_food, self.fav_match, self.other_match = p_menu, p_food, fav_match, other_match
        self.calls: list[list[str]] = []
        self._gate_calls = 0

    async def score(self, jpeg: bytes, texts: list[str]) -> dict:
        self.calls.append(texts)
        if texts == FakeScorer.gate_prompts():
            self._gate_calls += 1
            p_food, p_menu = (self.p_food, 1 - self.p_food) if self._gate_calls == 1 else (1 - self.p_menu, self.p_menu)
            rest = max(0.0, 1 - p_food - p_menu)
            return {"cosine": [0, 0, 0], "p_match": [p_menu, p_food, rest], "p_choice": [p_menu, p_food, rest],
                    "scale": 100.0, "bias": -16.0, "timing_ms": 1}
        p_match = [self.fav_match if "pad" in t else self.other_match for t in texts]
        n_fav = sum(1 for t in texts if "pad" in t) or 1
        n_other = len(texts) - n_fav
        p_choice = [(0.8 / n_fav) if "pad" in t else (0.2 / max(1, n_other)) for t in texts]
        return {"cosine": [0.2 if "pad" in t else 0.1 for t in texts], "p_match": p_match, "p_choice": p_choice,
                "scale": 100.0, "bias": -16.0, "timing_ms": 1}

    @staticmethod
    def gate_prompts() -> list[str]:
        from dishmatch_core.prompts import SCORER_GATE_PROMPTS
        return SCORER_GATE_PROMPTS

    async def healthy(self) -> bool:
        return True


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buf, format="PNG")
    return buf.getvalue()


def _client(reader=None, decider=None, scorer=None, **env) -> tuple[TestClient, Components]:
    # the d1 tests below predate the scorer; they select DECISION_MODEL=d1 explicitly
    settings = Settings(**{"MODEL_BACKEND": "remote", "DECISION_MODEL": "d1", **env})
    comps = Components(settings=settings, reader=reader or FakeReader(), decider=decider or FakeDecider(),
                       scorer=scorer or FakeScorer())
    return TestClient(create_app(comps)), comps


def _files(n_menus=1):
    return [("dish_image", ("d.png", _png(), "image/png"))] + [("menu_images", (f"m{i}.png", _png(), "image/png")) for i in range(n_menus)]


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
    many = {"menu_language": "en", "items": [{"name_original": f"Dish {i}", "name_english": f"Dish {i}" + (" Pad" if i == 7 else ""),
                                              "description_visual": f"d{i}"} for i in range(20)]}
    c, comps = _client(reader=FakeReader(docs=[many]))
    r = c.post("/api/match", files=_files(1), data={"top_k": 5})
    assert r.status_code == 200, r.text
    decide_calls = [q for q in comps.decider.calls if any(k.startswith("match_") for k in q) or "dish" in q]
    assert len(decide_calls) == 2 and "dish" not in decide_calls[0] and len(decide_calls[1]["dish"]["criteria"]) == 9
    assert r.json()["decision"]["winner_id"] == "m0-08" and len(r.json()["ranking"]) == 5


def test_bad_image_and_too_many_menus():
    c, _ = _client(MAX_MENU_IMAGES=2)
    r = c.post("/api/match", files=[("dish_image", ("d.txt", b"nope", "text/plain")), ("menu_images", ("m.png", _png(), "image/png"))])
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
    r = c.post("/api/match/text", files=[("dish_image", ("d.png", _png(), "image/png"))], data={"dish_names": "Pad See Ew, Green curry"})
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
    many = {"menu_language": "en", "items": [{"name_original": f"Dish {i}", "name_english": f"Dish {i}" + (" Pad" if i == 25 else ""),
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


def test_model_auth_only_for_https_services():
    from api.clients.auth import IdTokenAuth, audience_of, model_auth

    assert model_auth("none", "https://scorer.example.run.app") is None
    assert model_auth("id-token", "http://127.0.0.1:9") is None            # placeholder / plain http: no token
    auth = model_auth("id-token", "https://scorer.example.run.app/v1")
    assert isinstance(auth, IdTokenAuth) and auth.audience == "https://scorer.example.run.app"
    assert audience_of("https://a.b.run.app/v1/chat") == "https://a.b.run.app"


async def test_scorer_client_waits_through_a_cold_start():
    """Cloud Run answers 429 while the scorer's only instance starts; the client retries within its timeout."""
    import httpx
    from api.clients.scorer import ScorerClient

    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True, "model_id": "all-vertex-v3-lora"})
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, text="Rate exceeded.")
        if len(calls) == 2:   # Cloud Run's own error page while the instance starts, not the scorer's JSON
            return httpx.Response(500, text="<html><h1>Error: Server Error</h1>Please try again in 30 seconds.</html>",
                                  headers={"content-type": "text/html; charset=utf-8"})
        return httpx.Response(200, json={"cosine": [0.2], "p_match": [0.9], "p_choice": [1.0], "scale": 100.0, "bias": -16.0, "timing_ms": 1})

    client = ScorerClient("http://scorer", "key", timeout_s=20.0, transport=httpx.MockTransport(handler))
    data = await client.score(b"jpeg", ["pad see ew"])
    assert data["p_match"] == [0.9] and len(calls) == 3
    assert client.info["model_id"] == "all-vertex-v3-lora"      # learned from the first match, no /health poll needed
