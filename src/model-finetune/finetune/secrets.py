"""W&B API key from Google Secret Manager, so it never sits in the image or the job definition.

On Vertex AI set ``WANDB_API_KEY_SECRET=projects/<project>/secrets/wandb-api-key/versions/latest``;
the job's service account needs ``roles/secretmanager.secretAccessor`` on that secret.
Locally, put ``WANDB_API_KEY`` in .env instead (or run with WANDB_MODE=offline).
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("finetune")


def load_wandb_key() -> None:
    if os.environ.get("WANDB_API_KEY"):
        return
    name = os.environ.get("WANDB_API_KEY_SECRET", "")
    if not name:
        return
    try:
        from google.cloud import secretmanager

        client = secretmanager.SecretManagerServiceClient()
        os.environ["WANDB_API_KEY"] = client.access_secret_version(name=name).payload.data.decode().strip()
        log.info("W&B key loaded from Secret Manager (%s)", name.rsplit("/versions", 1)[0])
    except Exception as exc:  # noqa: BLE001
        log.warning("could not read %s from Secret Manager (%s); W&B will log offline", name, exc)
