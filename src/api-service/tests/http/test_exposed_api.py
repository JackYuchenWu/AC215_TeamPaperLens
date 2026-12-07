"""HTTP tests against a running, exposed deployment of the app: nothing is imported from the app.

The other layers start the application inside pytest. These tests only know a URL, API_BASE_URL,
and talk to it through the public entry point (the nginx web container, which proxies /api/*,
/health, /docs and /openapi.json to the API), exactly like a browser. Without API_BASE_URL every
test here is skipped.

Where they run:
  * CI, on every pull request (job "api-integration" in ci.yml): against the two containers of
    docker-compose.yml + docker-compose.e2e.yml, the API on fake models. API_FAKE_MODELS=1 then
    also enables the end-to-end match flows (``@fake_models``), whose answers the fakes fix.
  * CD, after every deploy to GKE (cd.yml): against the public load balancer, read-only checks only
    (API_FAKE_MODELS unset, so the match flows skip): nothing that would wake up a GPU model service.

    API_BASE_URL=http://localhost:3000 API_FAKE_MODELS=1 pytest tests/http -m http
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

BASE_URL = os.environ.get("API_BASE_URL", "").rstrip("/")
FAKE_MODELS = os.environ.get("API_FAKE_MODELS", "") == "1"
SAMPLES = Path(__file__).resolve().parents[4] / "docs" / "samples"

pytestmark = pytest.mark.skipif(not BASE_URL, reason="API_BASE_URL is not set: no deployment to test")
fake_models = pytest.mark.skipif(not FAKE_MODELS, reason="needs the API on fake models (API_FAKE_MODELS=1)")


@pytest.fixture(scope="module")
def http() -> httpx.Client:
    with httpx.Client(base_url=BASE_URL, timeout=30, follow_redirects=True) as client:
        yield client


def _sample(name: str, mime: str) -> tuple[str, bytes, str]:
    path = SAMPLES / name
    if not path.exists():
        pytest.skip(f"{path} not found (run from a checkout of the repository)")
    return name, path.read_bytes(), mime


# --- read-only checks: safe against production -------------------------------------------------------

def test_frontend_is_served(http):
    r = http.get("/")
    assert r.status_code == 200
    assert '<div id="root"' in r.text


def test_unknown_page_falls_back_to_the_single_page_app(http):
    r = http.get("/some/client/route")
    assert r.status_code == 200 and '<div id="root"' in r.text


def test_version_reports_models_and_thresholds(http):
    r = http.get("/api/version")
    assert r.status_code == 200
    body = r.json()
    assert body["api"]
    assert body["thresholds"]
    assert r.headers.get("X-Request-Id")


def test_openapi_lists_the_public_routes(http):
    r = http.get("/openapi.json")
    assert r.status_code == 200
    paths = r.json()["paths"]
    for route in ("/health", "/api/version", "/api/match", "/api/match/text", "/api/menu/parse"):
        assert route in paths


def test_interactive_docs_are_served(http):
    assert http.get("/docs").status_code == 200


def test_wrong_file_type_is_rejected_before_any_model_call(http):
    r = http.post("/api/match", files=[("dish_image", ("notes.txt", b"hello", "text/plain")),
                                       ("menu_images", ("notes.txt", b"hello", "text/plain"))])
    assert r.status_code == 400
    body = r.json()
    assert "dish_image" in body["error"]
    assert body["request_id"] == r.headers["X-Request-Id"]


def test_missing_menu_is_a_readable_validation_error(http):
    r = http.post("/api/match", files=[("dish_image", ("notes.txt", b"hello", "text/plain"))])
    assert r.status_code == 400
    assert r.json()["detail"]["field"] == "menu_images"


# --- full flows: only against the API on fake models ---------------------------------------------------

@fake_models
def test_health_reports_every_stage_up(http):
    r = http.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and all(r.json()["stages"].values())


@fake_models
def test_upload_dish_and_menu_photos_and_get_the_match(http):
    files = [("dish_image", _sample("dish_photo.jpg", "image/jpeg")),
             ("menu_images", _sample("menu_photo.png", "image/png"))]
    r = http.post("/api/match", files=files, data={"top_k": "3", "explain": "true"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"]["winner_id"] == "m0-01" and not body["decision"]["abstained"]
    assert body["ranking"][0]["name_english"] == "Pad Thai"
    assert body["menus"][0]["menu_language"] == "th"
    assert body["request_id"] == r.headers["X-Request-Id"]


@fake_models
def test_parse_menu_then_rank_typed_names(http):
    parsed = http.post("/api/menu/parse", files=[("menu_images", _sample("menu_photo.png", "image/png"))])
    assert parsed.status_code == 200, parsed.text
    names = [i["name_english"] for i in parsed.json()["menus"][0]["items"] if i["is_food"]]
    assert "Pad Thai" in names

    r = http.post("/api/match/text", files=[("dish_image", _sample("dish_photo.jpg", "image/jpeg"))],
                  data={"dish_names": ", ".join(names)})
    assert r.status_code == 200, r.text
    assert r.json()["ranking"][0]["name_english"] == "Pad Thai"


@fake_models
def test_a_photo_that_is_not_a_menu_gets_422(http):
    dish = _sample("dish_photo.jpg", "image/jpeg")
    # the fake gate calls any image of at most 512 px a dish, so a dish photo sent as the menu is refused
    r = http.post("/api/match", files=[("dish_image", dish), ("menu_images", dish)])
    assert r.status_code == 422, r.text
    assert "menu" in r.json()["error"].lower()
