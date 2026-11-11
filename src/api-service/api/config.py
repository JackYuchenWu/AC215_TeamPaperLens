"""Backend configuration, read from environment variables (see .env.example)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    model_backend: str = Field("remote", alias="MODEL_BACKEND")
    vllm_url: str = Field("http://host.docker.internal:8001/v1", alias="VLLM_URL")
    vllm_model: str = Field("qwen3.5-4b", alias="VLLM_MODEL")
    d1_url: str = Field("http://host.docker.internal:8002", alias="D1_URL")
    model_api_key: str = Field("", alias="MODEL_API_KEY")
    # none:     plain HTTP to the model services (Docker Compose)
    # id-token: the services are private Cloud Run services; send a Google identity token for
    #           this service account in X-Serverless-Authorization (api/clients/auth.py)
    model_auth: str = Field("none", alias="MODEL_AUTH")
    # siglip: SigLIP 2 scorer service on the GPU VM (gate + match); the default
    # qwen:   the menu-reading VLM judges with first-token log-probabilities (ablation)
    # d1:     LiquidAI d1-2B through d1-server (experiments only)
    decision_model: str = Field("siglip", alias="DECISION_MODEL")
    decision_model_name: str = Field("LiquidAI/d1-2B", alias="DECISION_MODEL_NAME")
    scorer_url: str = Field("http://host.docker.internal:8003", alias="SCORER_URL")
    scorer_model_name: str = Field("google/siglip2-so400m-patch16-384", alias="SCORER_MODEL_NAME")
    scorer_text: str = Field("name+desc", alias="SCORER_TEXT")

    top_k: int = Field(5, alias="TOP_K")
    max_menu_images: int = Field(5, alias="MAX_MENU_IMAGES")
    max_image_bytes: int = Field(15 * 1024 * 1024, alias="MAX_IMAGE_BYTES")
    menu_max_side: int = Field(2048, alias="MENU_MAX_SIDE")
    dish_max_side: int = Field(512, alias="DISH_MAX_SIDE")
    explain_default: bool = Field(False, alias="EXPLAIN_DEFAULT")

    # Abstention thresholds. Off by default (never abstain): SigLIP's sigmoid is a poor absolute
    # signal on menu names (a quarter of true matches score under 0.1), so the app always returns
    # the top dish until thresholds are calibrated on "not on the menu" samples (milestone M5).
    tau_none: float = Field(1.0, alias="TAU_NONE")
    tau_match: float = Field(0.0, alias="TAU_MATCH")
    # confidence bands on confidence_score = 1 / perplexity of the match distribution
    conf_high: float = Field(0.75, alias="CONF_HIGH")
    conf_medium: float = Field(0.40, alias="CONF_MEDIUM")
    gate_menu_min: float = Field(0.5, alias="GATE_MENU_MIN")
    gate_food_min: float = Field(0.5, alias="GATE_FOOD_MIN")
    gate_enabled: bool = Field(True, alias="GATE_ENABLED")

    read_timeout_s: float = Field(120.0, alias="READ_TIMEOUT_S")
    decide_timeout_s: float = Field(60.0, alias="DECIDE_TIMEOUT_S")
    menu_max_tokens: int = Field(3000, alias="MENU_MAX_TOKENS")

    allowed_origins: str = Field("*", alias="ALLOWED_ORIGINS")
    data_version: str = Field("v2", alias="DATA_VERSION")
    model_version: str = Field("v2", alias="MODEL_VERSION")
    model_card_path: str = Field("", alias="MODEL_CARD_PATH")

    def apply_model_card(self) -> dict:
        """Thresholds calibrated by model-training override the env defaults when a card is present."""
        if not self.model_card_path:
            return {}
        path = Path(self.model_card_path)
        if not path.exists():
            return {}
        try:
            card = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        thresholds = card.get("thresholds") or {}
        for key in ("tau_none", "tau_match", "conf_high", "conf_medium"):
            if key in thresholds:
                setattr(self, key, float(thresholds[key]))
        return card

    def origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()] or ["*"]
