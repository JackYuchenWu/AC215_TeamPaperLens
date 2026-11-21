"""System tests: complete user flows against a running server, over real HTTP.

Each test starts the real application (api.main.create_app) under uvicorn on a free localhost
port and talks to it with an httpx client, exactly as the frontend's nginx proxy does: multipart
uploads of real photos (docs/samples), JSON responses, request-id headers, error bodies. Only the
GPU model services are stand-ins (tests/fakes.py), because CI has no GPU or weights; the full
stack with the frontend container is covered by the CI `build` job's smoke test.

Flows covered (the primary user journeys of the app):
  1. open the app (health + version), upload a dish photo and a menu photo, get the match
  2. two-step: parse the menu, then rank dish names the user typed
  3. ask again with the same menu: the parsed menu comes from the cache
  4. user mistakes: wrong file type, missing menu, too many menus, a photo that is not a menu
  5. a model service goes down, the user gets a 503, and the next try succeeds once it is back
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import io

import httpx
import pytest
import uvicorn
from PIL import Image

from api.config import Settings
from api.main import create_app
from api.pipeline import Components
from tests.fakes import FakeDecider, FakeReader, FakeScorer, png

SAMPLES = Path(__file__).resolve().parents[4] / "docs" / "samples"


def _sample(name: str, fallback_size: tuple[int, int]) -> tuple[str, bytes, str]:
    """A real photo from docs/samples when the repo is checked out; a generated PNG of a similar
    size otherwise (e.g. inside the api-service image, which does not ship docs/)."""
    path = SAMPLES / name
    if path.exists():
        mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return name, path.read_bytes(), mime
    return name, png(fallback_size), "image/png"


DISH = _sample("dish_photo.jpg", (224, 224))
MENU = _sample("menu_photo.png", (1000, 1488))


def dish_or_menu(jpeg: bytes) -> str:
    """Stand-in for the SigLIP gate: tells the two photos apart by size. The pipeline resizes the
    dish to at most 512 px (DISH_MAX_SIDE) and keeps menus up to 2048 px, and the menu sample is
    larger than 512 px, so a long side above 512 means a menu."""
    return "menu" if max(Image.open(io.BytesIO(jpeg)).size) > 512 else "dish"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def live_server(reader=None, scorer=None, **env) -> Iterator[tuple[httpx.Client, Components]]:
    """Runs the app under uvicorn in a background thread; yields an HTTP client bound to it."""
    settings = Settings(**{"MODEL_BACKEND": "remote", "DECISION_MODEL": "siglip", **env})
    comps = Components(settings=settings, reader=reader or FakeReader(), decider=FakeDecider(),
                       scorer=scorer or FakeScorer(classify=dish_or_menu))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(comps), host="127.0.0.1", port=port, log_level="warning",
                                           lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.02)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10) as client:
            yield client, comps
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def _upload(dish=DISH, menus=(MENU,)) -> list[tuple[str, tuple[str, bytes, str]]]:
    return [("dish_image", dish)] + [("menu_images", m) for m in menus]


def test_open_app_upload_photos_and_get_a_match():
    with live_server() as (http, _):
        # 1. the frontend polls /health on load and shows "live" when every stage is up
        health = http.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok" and all(health.json()["stages"].values())
        assert http.get("/api/version").json()["thresholds"]

        # 2. the user picks a dish photo and a menu photo and presses "Find my dish"
        r = http.post("/api/match", files=_upload(), data={"top_k": "3", "explain": "true"})
        assert r.status_code == 200, r.text
        body = r.json()

        # 3. the result card: the winner, its confidence, the next candidates, the menu that was read
        decision = body["decision"]
        assert decision["winner_id"] == "m0-01" and not decision["abstained"]
        assert decision["confidence_level"] in {"low", "medium", "high"}
        assert 0 < decision["confidence_score"] <= 1
        assert [i["name_english"] for i in body["ranking"]][:2] == ["Pad Thai", "Rad Na"]
        assert all(i["name_english"] != "Thai iced tea" for i in body["ranking"])     # drinks never ranked
        assert body["menus"][0]["menu_language"] == "th" and len(body["menus"][0]["items"]) == 3
        assert body["timings_ms"]["total"] >= 0
        assert body["request_id"] == r.headers["X-Request-Id"]


def test_parse_menu_then_rank_typed_dish_names():
    with live_server() as (http, _):
        parsed = http.post("/api/menu/parse", files=[("menu_images", MENU)])
        assert parsed.status_code == 200, parsed.text
        names = [i["name_english"] for i in parsed.json()["menus"][0]["items"] if i["is_food"]]
        assert names == ["Pad Thai", "Rad Na"]

        r = http.post("/api/match/text", files=[("dish_image", DISH)], data={"dish_names": ", ".join(names)})
        assert r.status_code == 200, r.text
        assert r.json()["ranking"][0]["name_english"] == "Pad Thai"


def test_second_request_with_the_same_menu_uses_the_cache():
    reader = FakeReader()
    with live_server(reader=reader) as (http, _):
        first = http.post("/api/match", files=_upload())
        second = http.post("/api/match", files=_upload())
        assert first.status_code == second.status_code == 200
        assert reader.calls == 1                                  # the menu was read once
        assert any("cache" in w for w in second.json()["warnings"])
        assert first.json()["decision"]["winner_id"] == second.json()["decision"]["winner_id"]


def test_user_mistakes_get_one_readable_error_line():
    with live_server(MAX_MENU_IMAGES="2") as (http, _):
        wrong_type = http.post("/api/match", files=_upload(dish=("notes.txt", b"hello", "text/plain")))
        assert wrong_type.status_code == 400 and "dish_image" in wrong_type.json()["error"]
        assert wrong_type.json()["request_id"] == wrong_type.headers["X-Request-Id"]

        no_menu = http.post("/api/match", files=[("dish_image", DISH)])
        assert no_menu.status_code == 400 and no_menu.json()["detail"]["field"] == "menu_images"

        too_many = http.post("/api/match", files=_upload(menus=(MENU, MENU, MENU)))
        assert too_many.status_code == 400 and too_many.json()["detail"]["given"] == 3

    with live_server(scorer=FakeScorer(p_menu=0.1, classify=dish_or_menu)) as (http, _):
        not_a_menu = http.post("/api/match", files=_upload())
        assert not_a_menu.status_code == 422
        assert not_a_menu.json()["detail"]["image"] == "menu_images[0]"
        assert "menu" in not_a_menu.json()["error"].lower()


def test_model_outage_returns_503_and_the_retry_succeeds():
    reader = FakeReader(fail=True)
    with live_server(reader=reader) as (http, _):
        down = http.post("/api/match", files=_upload())
        assert down.status_code == 503 and down.json()["error"]

        reader.fail = False                                       # the reader comes back
        retry = http.post("/api/match", files=_upload())
        assert retry.status_code == 200 and retry.json()["decision"]["winner_id"] == "m0-01"


@pytest.mark.parametrize("path", ["/docs", "/openapi.json"])
def test_api_docs_are_served(path):
    with live_server() as (http, _):
        assert http.get(path).status_code == 200
