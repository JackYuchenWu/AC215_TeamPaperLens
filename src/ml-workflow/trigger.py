"""When the ML workflow must act on its own, without a person starting it: a new data version
should trigger retraining, and a newly promoted model should be deployed.
.github/workflows/ml-pipeline.yml runs these checks.

    python trigger.py new-data  --bucket B         is there a complete raw/vN newer than the last training?
    python trigger.py record    --bucket B --raw-version v2 --run R --job J --git-sha S
    gcloud run services describe dishmatch-scorer --region us-east4 --format json \\
        | python trigger.py promotion --bucket B   does latest.json name a model the scorer does not serve?

New data: a version folder gs://<bucket>/raw/vN/ counts once it holds the _COMPLETE marker, which the
upload writes last, so a half-uploaded dataset never starts a run. The last trained version is kept
in gs://<bucket>/pipeline-state/last_trained.json; without that file it is v1, the data of the
served model.

Each command prints one JSON object and, inside GitHub Actions, also writes its fields as step
outputs (key=value lines in $GITHUB_OUTPUT).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone

STATE = "pipeline-state/last_trained.json"
COMPLETE = "_COMPLETE"
DEFAULT_TRAINED = "v1"
_VERSION = re.compile(r"^v(\d+)$")


def version_key(version: str) -> int:
    m = _VERSION.match(version)
    return int(m.group(1)) if m else -1


def raw_versions(client, bucket: str) -> list[str]:
    """Complete raw data versions (raw/vN/ with a _COMPLETE marker, or v1), oldest first."""
    it = client.list_blobs(bucket, prefix="raw/", delimiter="/")
    list(it)                                          # the prefixes are filled while iterating
    found = []
    for prefix in getattr(it, "prefixes", []):
        version = prefix[len("raw/"):].strip("/")
        if version_key(version) < 0:
            continue
        if version == DEFAULT_TRAINED or client.bucket(bucket).blob(f"{prefix}{COMPLETE}").exists():
            found.append(version)
    return sorted(found, key=version_key)


def read_state(client, bucket: str) -> dict:
    blob = client.bucket(bucket).blob(STATE)
    if not blob.exists():
        return {"raw_version": DEFAULT_TRAINED}
    return json.loads(blob.download_as_text())


def check_new_data(client, bucket: str) -> dict:
    state = read_state(client, bucket)
    trained = state.get("raw_version", DEFAULT_TRAINED)
    versions = raw_versions(client, bucket)
    newer = [v for v in versions if version_key(v) > version_key(trained)]
    if not newer:
        return {"retrain": False, "raw_version": trained, "reason": f"no complete raw version newer than {trained}"}
    return {"retrain": True, "raw_version": newer[-1], "reason": f"new data: raw/{newer[-1]} (last trained on {trained})"}


def record(client, bucket: str, raw_version: str, run: str, job: str, git_sha: str) -> dict:
    state = {"raw_version": raw_version, "run": run, "job": job, "git_sha": git_sha,
             "submitted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    client.bucket(bucket).blob(STATE).upload_from_string(json.dumps(state, indent=1), content_type="application/json")
    return state


def deployed_model_id(service: dict) -> str | None:
    """The model folder the Cloud Run scorer serves, from `gcloud run services describe --format json`."""
    for container in service.get("spec", {}).get("template", {}).get("spec", {}).get("containers", []):
        for env in container.get("env", []):
            if env.get("name") == "SCORER_MODEL_DIR" and env.get("value"):
                return env["value"].rstrip("/").rsplit("/", 1)[-1]
    return None


def check_promotion(client, bucket: str, service: dict) -> dict:
    blob = client.bucket(bucket).blob("models/scorer/latest.json")
    if not blob.exists():
        return {"redeploy": False, "model_id": "", "deployed": deployed_model_id(service) or "",
                "reason": "no models/scorer/latest.json"}
    latest = json.loads(blob.download_as_text())
    deployed = deployed_model_id(service)
    if latest["model_id"] == deployed:
        return {"redeploy": False, "model_id": latest["model_id"], "deployed": deployed,
                "reason": "the scorer already serves the promoted model"}
    return {"redeploy": True, "model_id": latest["model_id"], "deployed": deployed or "",
            "reason": f"latest.json promotes {latest['model_id']}, the scorer serves {deployed}"}


def emit(result: dict) -> None:
    print(json.dumps(result))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            for k, v in result.items():
                f.write(f"{k}={str(v).lower() if isinstance(v, bool) else v}\n")


def main(argv: list[str] | None = None, client=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["new-data", "record", "promotion"])
    p.add_argument("--bucket", default=os.environ.get("GCS_BUCKET") or "ac215-513523-dishmatch")
    p.add_argument("--raw-version", default=DEFAULT_TRAINED)
    p.add_argument("--run", default="")
    p.add_argument("--job", default="")
    p.add_argument("--git-sha", default="")
    a = p.parse_args(argv)
    if client is None:
        from google.cloud import storage

        client = storage.Client()
    if a.command == "new-data":
        result = check_new_data(client, a.bucket)
    elif a.command == "record":
        result = record(client, a.bucket, a.raw_version, a.run, a.job, a.git_sha)
    else:
        text = sys.stdin.read().strip()
        result = check_promotion(client, a.bucket, json.loads(text) if text else {})
    emit(result)
    return result


if __name__ == "__main__":
    main()
