"""Pydantic models: the single source of truth for every shape that crosses a boundary.

* ``MenuDocLLM`` / ``MenuItemLLM``  what the menu-reading model must produce (its JSON schema is
  handed to vLLM as the structured-output grammar).
* ``MenuDoc`` / ``MenuItem``         the same document after the backend assigned ids and a menu index.
* ``Candidate``, ``RankedItem``, ``Decision``, ``MatchResponse``  the API response.
* ``GateResult``, ``Explanation``, ``HealthResponse``             smaller contracts.

The frontend's ``types.ts`` mirrors these; a test compares it against ``/openapi.json``.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_PRICE_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


class MenuItemLLM(BaseModel):
    """One dish line as the menu-reading model returns it (no ids; the backend assigns them)."""

    model_config = ConfigDict(extra="ignore")

    section: str | None = None
    name_original: str = Field(description="Exact spelling as printed on the menu")
    name_english: str = Field(description="English translation or transliteration")
    description_visual: str = Field(description="One short sentence: how the dish looks when served")
    price: float | None = None
    currency: str | None = None
    is_food: bool = True

    @field_validator("price", mode="before")
    @classmethod
    def _coerce_price(cls, v: Any) -> float | None:
        if v is None or v == "":
            return None
        if isinstance(v, (int, float)):
            return float(v)
        m = _PRICE_RE.search(str(v))
        return float(m.group().replace(",", ".")) if m else None

    @field_validator("section", "name_original", "name_english", "description_visual", "currency", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @field_validator("description_visual")
    @classmethod
    def _cap_description(cls, v: str) -> str:
        return v[:200]


class MenuDocLLM(BaseModel):
    """A whole menu image as the menu-reading model returns it."""

    model_config = ConfigDict(extra="ignore")

    menu_language: str = Field("und", description="ISO 639-1 code of the menu text, or 'und'")
    currency: str | None = Field(None, description="ISO 4217 code if printed or inferable")
    cuisine_hint: str | None = Field(None, description="e.g. Thai, Sichuan, Italian")
    items: list[MenuItemLLM] = Field(default_factory=list)

    @field_validator("items")
    @classmethod
    def _drop_empty(cls, v: list[MenuItemLLM]) -> list[MenuItemLLM]:
        return [i for i in v if i.name_original]


class MenuItem(MenuItemLLM):
    id: str


class MenuDoc(BaseModel):
    menu_index: int
    menu_language: str = "und"
    currency: str | None = None
    cuisine_hint: str | None = None
    items: list[MenuItem] = Field(default_factory=list)

    @classmethod
    def from_llm(cls, doc: MenuDocLLM, menu_index: int) -> "MenuDoc":
        items = [MenuItem(id=f"m{menu_index}-{i + 1:02d}", **it.model_dump()) for i, it in enumerate(doc.items)]
        return cls(menu_index=menu_index, menu_language=doc.menu_language, currency=doc.currency,
                   cuisine_hint=doc.cuisine_hint, items=items)


class Candidate(MenuItem):
    """A food item from any of the menus, as scored by the decision model."""

    menu_index: int


class RankedItem(BaseModel):
    id: str
    menu_index: int
    name_original: str
    name_english: str
    description_visual: str
    section: str | None = None
    price: float | None = None
    currency: str | None = None
    p_match: float = Field(ge=0.0, le=1.0)
    p_choice: float = Field(ge=0.0, le=1.0)
    rank: int


class Decision(BaseModel):
    winner_id: str | None
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool
    p_none: float = Field(ge=0.0, le=1.0)
    reason: str | None = None


class MatchResponse(BaseModel):
    mode: str
    menus: list[MenuDoc]
    ranking: list[RankedItem]
    decision: Decision
    timings_ms: dict[str, int]
    versions: dict[str, str]
    warnings: list[str] = Field(default_factory=list)


class GateResult(BaseModel):
    image: str                       # "dish_image" or "menu_images[i]"
    p_menu: float | None = None
    p_food: float | None = None
    passed: bool


class Explanation(BaseModel):
    """What the explanation call must return."""

    model_config = ConfigDict(extra="ignore")
    reason: str = Field(description="One sentence, at most 40 words, why the winner over the runner-up")

    @field_validator("reason")
    @classmethod
    def _trim(cls, v: str) -> str:
        words = v.strip().split()
        return " ".join(words[:40])


class HealthResponse(BaseModel):
    status: str
    mode: str
    stages: dict[str, bool]


class ErrorBody(BaseModel):
    error: str
    detail: dict[str, Any] = Field(default_factory=dict)
