"""The API with fake models, for the browser end-to-end tests.

docker-compose.e2e.yml starts the api-service container with this app instead of api.main:app.
Everything is the real application: the routes, the photo checks, the pipeline, the cache and the
error handling. Only the two GPU model services are replaced, by the same fakes the other test
layers use (tests/fakes.py), so the stack runs in CI without a GPU.

The fake reader always returns the small Thai menu in fakes.MENU_A, and the fake scorer prefers
"Pad Thai". A short pause in the match step gives the browser time to show the loading state.
"""

from __future__ import annotations

import asyncio
import os

from fastapi import FastAPI

from api.config import Settings
from api.main import create_app
from api.pipeline import Components
from tests.fakes import FakeDecider, FakeReader, FakeScorer, dish_or_menu

MATCH_DELAY_S = float(os.environ.get("E2E_MATCH_DELAY_S", "1.0"))


class SlowFakeScorer(FakeScorer):
    """The fake scorer, with a pause before it ranks the menu items (not before the photo check)."""

    async def score(self, jpeg: bytes, texts: list[str]) -> dict:
        if texts != FakeScorer.gate_prompts():
            await asyncio.sleep(MATCH_DELAY_S)
        return await super().score(jpeg, texts)


def build_app() -> FastAPI:
    settings = Settings(MODEL_BACKEND="remote", DECISION_MODEL="siglip")
    components = Components(settings=settings, reader=FakeReader(), decider=FakeDecider(),
                            scorer=SlowFakeScorer(classify=dish_or_menu))
    return create_app(components)


app = build_app()
