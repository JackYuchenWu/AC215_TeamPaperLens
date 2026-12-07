"""Unit tests for the model clients (api/clients), each against an httpx.MockTransport.

No server runs: the transport answers every request in-process, so these tests pin down how
each client builds its request, parses the answer, and turns HTTP failures into the typed
pipeline errors (ModelUnavailable -> 503, ModelTimeout -> 504).
"""

from __future__ import annotations

import base64
import json
import math
import time

import httpx
import pytest

from api.clients import auth as auth_mod
from api.clients.auth import HEADER, IdTokenAuth, _expiry, audience_of, model_auth
from api.clients.d1 import D1Client
from api.clients.scorer import ScorerClient
from api.clients.vllm import VllmMenuReader
from api.errors import ModelTimeout, ModelUnavailable
from tests.fakes import MENU_A

JPEG = b"\xff\xd8fake-jpeg"


# --- helpers ---------------------------------------------------------------------------------------

def chat_completion(content: str | None, logprobs: dict | None = None, finish: str = "stop") -> dict:
    """Minimal OpenAI chat.completion body, as vLLM returns it."""
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "qwen3.5-4b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": finish, "logprobs": logprobs}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}


def top_logprobs(probs: dict[str, float]) -> dict:
    alts = [{"token": t, "logprob": math.log(p), "bytes": None} for t, p in probs.items()]
    first = alts[0]
    return {"content": [{"token": first["token"], "logprob": first["logprob"], "bytes": None, "top_logprobs": alts}]}


def reader_with(handler, retries: int = 0) -> VllmMenuReader:
    reader = VllmMenuReader("http://vllm/v1", "key", "qwen3.5-4b", timeout_s=5.0,
                            transport=httpx.MockTransport(handler))
    reader._client = reader._client.with_options(max_retries=retries)   # no backoff waits in tests
    return reader


def jwt_with_exp(exp: float) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).decode().rstrip("=")
    return f"header.{payload}.signature"


# --- vLLM menu reader --------------------------------------------------------------------------------

async def test_vllm_read_menu_sends_image_and_schema_and_parses_the_doc():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json=chat_completion(json.dumps(MENU_A)))

    doc = await reader_with(handler).read_menu(JPEG)
    assert [i.name_english for i in doc.items] == ["Pad Thai", "Rad Na", "Thai iced tea"]
    body = seen[0]
    assert body["temperature"] == 0.0 and body["response_format"]["type"] == "json_schema"
    image_part = body["messages"][1]["content"][0]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")


async def test_vllm_read_menu_rejects_an_invalid_document():
    reader = reader_with(lambda r: httpx.Response(200, json=chat_completion('{"items": "not a list"}')))
    with pytest.raises(ModelUnavailable, match="invalid document"):
        await reader.read_menu(JPEG)


async def test_vllm_http_error_becomes_model_unavailable():
    reader = reader_with(lambda r: httpx.Response(400, json={"error": {"message": "bad request"}}))
    with pytest.raises(ModelUnavailable):
        await reader.read_menu(JPEG)


async def test_vllm_timeout_becomes_model_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ModelTimeout):
        await reader_with(handler).read_menu(JPEG)


async def test_vllm_explain_trims_quotes_and_records_usage():
    reader = reader_with(lambda r: httpx.Response(200, json=chat_completion('"Thin noodles with peanuts."')))
    exp = await reader.explain(JPEG, "Why Pad Thai?")
    assert exp.reason == "Thin noodles with peanuts."
    assert reader.last_usage["prompt_tokens"] == 11


async def test_vllm_explain_falls_back_to_a_default_sentence():
    reader = reader_with(lambda r: httpx.Response(200, json=chat_completion("")))
    assert (await reader.explain(JPEG, "?")).reason == "No explanation available."


async def test_vllm_judge_normalises_letter_logprobs():
    probs = {"A": 0.6, "B": 0.2, "x": 0.1}          # "x" is not an option and is ignored
    reader = reader_with(lambda r: httpx.Response(200, json=chat_completion("A", logprobs=top_logprobs(probs))))
    out = await reader.judge(JPEG, [("m0-01", "Pad Thai"), ("m0-02", "Rad Na")])
    assert out["m0-01"] == pytest.approx(0.75) and out["m0-02"] == pytest.approx(0.25)


async def test_vllm_judge_falls_back_to_the_generated_letter():
    reader = reader_with(lambda r: httpx.Response(200, json=chat_completion("B")))
    out = await reader.judge(JPEG, [("a", "one"), ("b", "two")])
    assert out == {"a": 0.0, "b": 1.0}


async def test_vllm_judge_limits():
    reader = reader_with(lambda r: httpx.Response(500))
    assert await reader.judge(JPEG, []) == {}
    with pytest.raises(ValueError):
        await reader.judge(JPEG, [(str(i), "x") for i in range(21)])


async def test_vllm_status_ready_down_starting():
    assert await reader_with(lambda r: httpx.Response(200)).status() == "ready"
    assert await reader_with(lambda r: httpx.Response(503)).healthy() is False

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    assert await reader_with(refuse).status() == "down"
    assert await reader_with(slow).status() == "starting"


async def test_vllm_health_url_drops_the_v1_suffix():
    paths: list[str] = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(200)

    await reader_with(handler).status()
    assert paths == ["/health"]


# --- d1 decision client ------------------------------------------------------------------------------

def d1_with(handler) -> D1Client:
    return D1Client("http://d1", "secret", timeout_s=5.0, transport=httpx.MockTransport(handler))


async def test_d1_ask_posts_state_questions_and_image():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"answers": {"is_food": {"noul": 0.9}}, "timing_ms": 12})

    out = await d1_with(handler).ask({"items": []}, {"is_food": {"q": "?"}}, JPEG, set_size=8)
    assert out == {"is_food": {"noul": 0.9}}
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/ask" and seen[0].headers["authorization"] == "Bearer secret"
    assert body["set_size"] == 8 and base64.b64decode(body["image_b64"]) == JPEG


async def test_d1_without_image_sends_null():
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={})

    assert await d1_with(handler).ask(None, {}, None) == {}
    assert seen[0]["image_b64"] is None


async def test_d1_errors_map_to_typed_errors():
    with pytest.raises(ModelUnavailable, match="returned 500"):
        await d1_with(lambda r: httpx.Response(500, text="boom")).ask(None, {}, None)

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ModelUnavailable):
        await d1_with(refuse).ask(None, {}, None)
    with pytest.raises(ModelTimeout):
        await d1_with(slow).ask(None, {}, None)


async def test_d1_healthy():
    assert await d1_with(lambda r: httpx.Response(200, json={"ready": True})).healthy() is True
    assert await d1_with(lambda r: httpx.Response(200, json={"ready": False})).healthy() is False
    assert await d1_with(lambda r: httpx.Response(200, text="not json")).healthy() is False
    client = d1_with(lambda r: httpx.Response(503))
    assert await client.healthy() is False
    await client.aclose()


# --- SigLIP scorer client ----------------------------------------------------------------------------

async def test_scorer_client_waits_through_a_cold_start():
    """Cloud Run answers 429 while the scorer's only instance starts; the client retries within its timeout."""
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
        return httpx.Response(200, json={"cosine": [0.2], "p_match": [0.9], "p_choice": [1.0],
                                         "scale": 100.0, "bias": -16.0, "timing_ms": 1})

    client = ScorerClient("http://scorer", "key", timeout_s=20.0, transport=httpx.MockTransport(handler))
    data = await client.score(b"jpeg", ["pad see ew"])
    assert data["p_match"] == [0.9] and len(calls) == 3
    assert client.info["model_id"] == "all-vertex-v3-lora"      # learned from the first match, no /health poll needed


async def test_scorer_json_500_is_not_retried():
    calls: list[int] = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500, json={"detail": "CUDA out of memory"})

    client = ScorerClient("http://scorer", "", timeout_s=20.0, transport=httpx.MockTransport(handler))
    with pytest.raises(ModelUnavailable, match="returned 500"):
        await client.score(JPEG, ["x"])
    assert len(calls) == 1


async def test_scorer_transport_errors():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ModelUnavailable):
        await ScorerClient("http://s", "", transport=httpx.MockTransport(refuse)).score(JPEG, ["x"])
    with pytest.raises(ModelTimeout):
        await ScorerClient("http://s", "", transport=httpx.MockTransport(slow)).score(JPEG, ["x"])


async def test_scorer_status_states():
    def client(handler):
        return ScorerClient("http://s", "", transport=httpx.MockTransport(handler))

    assert await client(lambda r: httpx.Response(200, json={"ready": False})).status() == "starting"
    assert await client(lambda r: httpx.Response(200, text="<html>")).status() == "down"
    assert await client(lambda r: httpx.Response(404)).status() == "down"
    ready = client(lambda r: httpx.Response(200, json={"ready": True, "model_id": "m"}))
    assert await ready.healthy() is True and ready.info["model_id"] == "m"
    await ready.aclose()


# --- service-to-service auth -------------------------------------------------------------------------

def test_model_auth_only_for_https_services():
    assert model_auth("none", "https://scorer.example.run.app") is None
    assert model_auth("id-token", "http://127.0.0.1:9") is None            # placeholder / plain http: no token
    auth = model_auth("id-token", "https://scorer.example.run.app/v1")
    assert isinstance(auth, IdTokenAuth) and auth.audience == "https://scorer.example.run.app"
    assert audience_of("https://a.b.run.app/v1/chat") == "https://a.b.run.app"


def test_expiry_reads_the_jwt_exp_claim():
    assert _expiry(jwt_with_exp(1234.0)) == 1234.0
    assert _expiry("not-a-jwt") == 0.0
    assert _expiry("a.!!!.c") == 0.0


def test_id_token_is_cached_until_close_to_expiry(monkeypatch):
    fetched: list[int] = []
    exp = time.time() + 3600

    def fetch(self):
        fetched.append(1)
        return jwt_with_exp(exp)

    monkeypatch.setattr(IdTokenAuth, "_fetch", fetch)
    auth = IdTokenAuth("https://svc.run.app")
    request = httpx.Request("GET", "https://svc.run.app/health")
    signed = next(auth.auth_flow(request))
    assert signed.headers[HEADER] == f"Bearer {jwt_with_exp(exp)}"
    auth.token()
    assert len(fetched) == 1                       # second call served from the cache
    auth._exp = time.time() + 10                   # inside the refresh margin -> fetch again
    auth.token()
    assert len(fetched) == 2


def test_id_token_comes_from_the_metadata_server(monkeypatch):
    def fake_get(url, params, headers, timeout):
        assert headers == {"Metadata-Flavor": "Google"} and params["audience"] == "https://svc.run.app"
        return httpx.Response(200, text="tok.en.value")

    monkeypatch.setattr(auth_mod.httpx, "get", fake_get)
    assert IdTokenAuth("https://svc.run.app")._fetch() == "tok.en.value"


def test_no_credentials_surfaces_as_a_connect_error(monkeypatch):
    import google.oauth2.id_token

    def no_metadata(*args, **kwargs):
        raise httpx.ConnectError("no metadata server")

    def no_adc(*args, **kwargs):
        raise RuntimeError("no application default credentials")

    monkeypatch.setattr(auth_mod.httpx, "get", no_metadata)
    monkeypatch.setattr(google.oauth2.id_token, "fetch_id_token", no_adc)
    with pytest.raises(httpx.ConnectError, match="no identity token"):
        IdTokenAuth("https://svc.run.app")._fetch()
