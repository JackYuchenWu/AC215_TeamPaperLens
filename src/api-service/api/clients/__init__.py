"""Clients for the model server. ``Protocol`` classes define what the pipeline needs so tests can
inject fakes."""

from __future__ import annotations

from typing import Any, Protocol

from dishmatch_core.schemas import Explanation, MenuDocLLM


class MenuReader(Protocol):
    name: str

    async def read_menu(self, jpeg: bytes) -> MenuDocLLM: ...

    async def explain(self, jpeg: bytes, user_prompt: str) -> Explanation: ...

    async def judge(self, jpeg: bytes, candidates: list[tuple[str, str]]) -> dict[str, float]: ...

    async def healthy(self) -> bool: ...


class Scorer(Protocol):
    name: str

    async def score(self, jpeg: bytes, texts: list[str]) -> dict[str, Any]: ...

    async def healthy(self) -> bool: ...


class DecisionClient(Protocol):
    name: str

    async def ask(self, state: Any, questions: dict[str, dict], jpeg: bytes | None, set_size: int = 16) -> dict[str, Any]: ...

    async def healthy(self) -> bool: ...
