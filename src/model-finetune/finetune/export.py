"""Export a trained LoRA variant as a self-contained scorer model for Cloud Run (STORAGE.md, F9/F13).

    python -m finetune.export --source gs://<bucket>/finetune-runs/<run>/model/<variant> \
        --baseline gs://<bucket>/finetune-runs/<run>/model/baseline --models-root gs://<bucket>/models/scorer \
        [--pipeline-job <name>] [--dry-run]

Steps (the order is part of the contract with the deploy side):
  1. Evaluate: the variant's test results must reach the absolute floor --min-menu-top1 and beat the
     zero-shot baseline (menu top-1 on CNFOOD-241 and BD-Food33, MS2 photos down by at most
     --max-regression) and must not be worse than latest.json (thresholds: src/ml-workflow/thresholds.json).
  2. Build: base model at the pinned revision in float32 -> merge the LoRA adapter -> write the trained
     log logit scale and bias into the weights -> save as float16 with the processor of the same revision.
  3. Verify: reload the saved folder with AutoModel/AutoProcessor only and check scale and bias.
  4. Upload every file except model_card.json, then model_card.json (marks the folder complete), then
     latest.json (the only file in models/scorer/ that is ever overwritten).
An existing models/scorer/<model_id>/ folder is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s | %(levelname)-7s | export | %(message)s")
log = logging.getLogger("export")

TEST_KEYS = ("bd33/en", "ccap/en", "cnfood241/en", "cnfood241/zh")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- storage (gs:// or a local folder, so the export is testable without GCS) ------------------------

class Store:
    def __init__(self, client=None) -> None:
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from google.cloud import storage

            self._client = storage.Client()
        return self._client

    @staticmethod
    def _split(uri: str) -> tuple[str, str]:
        b, _, n = uri[len("gs://"):].partition("/")
        return b, n

    def read_text(self, uri: str) -> str | None:
        if uri.startswith("gs://"):
            b, n = self._split(uri)
            blob = self.client.bucket(b).blob(n)
            return blob.download_as_text() if blob.exists() else None
        p = Path(uri)
        return p.read_text(encoding="utf-8") if p.exists() else None

    def exists(self, uri: str) -> bool:
        return self.read_text(uri) is not None if not uri.startswith("gs://") else \
            self.client.bucket(self._split(uri)[0]).blob(self._split(uri)[1]).exists()

    def download_dir(self, uri: str, dest: Path, only: tuple[str, ...]) -> None:
        if not uri.startswith("gs://"):
            import shutil

            for rel in only:
                src = Path(uri) / rel
                if src.is_dir():
                    shutil.copytree(src, dest / rel, dirs_exist_ok=True)
                elif src.exists():
                    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest / rel)
            return
        b, prefix = self._split(uri.rstrip("/") + "/")
        for blob in self.client.list_blobs(b, prefix=prefix):
            rel = blob.name[len(prefix):]
            if rel and not rel.endswith("/") and rel.startswith(only):
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                blob.download_to_filename(str(dest / rel))

    def upload_file(self, src: Path, uri: str, content_type: str | None = None) -> None:
        if uri.startswith("gs://"):
            b, n = self._split(uri)
            self.client.bucket(b).blob(n).upload_from_filename(str(src), content_type=content_type)
        else:
            import shutil

            Path(uri).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, uri)

    def write_json(self, uri: str, obj: dict) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
        self.upload_file(Path(f.name), uri, "application/json")
        Path(f.name).unlink()


# --- evaluation gate ---------------------------------------------------------------------------------

def brief(test: dict) -> dict:
    return {k: {"top1": test[k]["top1"], "menu_top1": test[k]["menu_top1"]} for k in TEST_KEYS if k in test}


def passes(new: dict, base: dict, latest: dict | None, min_gain: float, max_regression: float,
           min_menu_top1: float = 0.0) -> tuple[bool, list[str]]:
    """new/base: test maps (key -> evaluation result); latest: latest.json or None.

    The thresholds (src/ml-workflow/thresholds.json, documented in src/ml-workflow/README.md):
      * absolute floor: menu top-1 on CNFOOD-241 and BD-Food33 test menus >= min_menu_top1
      * beat zero-shot: menu top-1 on both >= zero-shot + min_gain
      * no regression on the MS2 photos (ccap/en): menu top-1 drops by at most max_regression
      * no worse than the served model in latest.json (sum of CNFOOD + BD menu top-1)
    """
    reasons = []
    for k in ("cnfood241/en", "bd33/en"):
        if k in new and new[k]["menu_top1"] < min_menu_top1:
            reasons.append(f"{k} menu_top1 {new[k]['menu_top1']:.4f} is below the floor {min_menu_top1:.4f}")
    for k in ("cnfood241/en", "bd33/en"):
        if k in new and k in base and new[k]["menu_top1"] - base[k]["menu_top1"] < min_gain:
            reasons.append(f"{k} menu_top1 {new[k]['menu_top1']:.4f} does not beat zero-shot {base[k]['menu_top1']:.4f}")
    if "ccap/en" in new and "ccap/en" in base and base["ccap/en"]["menu_top1"] - new["ccap/en"]["menu_top1"] > max_regression:
        reasons.append(f"ccap/en menu_top1 drops {base['ccap/en']['menu_top1'] - new['ccap/en']['menu_top1']:.4f} "
                       f"(> {max_regression})")
    if latest and latest.get("test"):
        old = latest["test"]
        score = lambda t: sum(t[k]["menu_top1"] for k in ("cnfood241/en", "bd33/en") if k in t)   # noqa: E731
        if score(new) < score(old):
            reasons.append(f"worse than latest.json ({latest.get('model_id')}): "
                           f"{score(new):.4f} < {score(old):.4f} (menu_top1 CNFOOD + BD)")
    return not reasons, reasons


# --- build -------------------------------------------------------------------------------------------

def build(run_dir: Path, out_dir: Path, base_model: str, base_revision: str) -> dict:
    """Merge the adapter in run_dir into the base model and save a float16 model + processor in out_dir."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoProcessor

    sb = json.loads((run_dir / "scale_bias.json").read_text())
    rev = base_revision or None
    log.info("loading %s@%s in float32", base_model, base_revision)
    base = AutoModel.from_pretrained(base_model, revision=rev, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(run_dir / "adapter")).merge_and_unload()
    with torch.no_grad():
        model.logit_scale.copy_(torch.tensor(sb["log_logit_scale"]).reshape(model.logit_scale.shape))
        model.logit_bias.copy_(torch.tensor(sb["logit_bias"]).reshape(model.logit_bias.shape))
    model = model.half()
    model.save_pretrained(str(out_dir), safe_serialization=True)
    AutoProcessor.from_pretrained(base_model, revision=rev).save_pretrained(str(out_dir))
    add_legacy_processor_files(out_dir, base_model, base_revision)
    log.info("saved merged float16 model to %s", out_dir)
    return sb


# transformers 5 saves the processor as processor_config.json + tokenizer.json; transformers 4 loaders
# look for these files. They are copied unchanged from the base model at the pinned revision, so the
# folder loads with either major version.
LEGACY_PROCESSOR_FILES = ("preprocessor_config.json", "special_tokens_map.json", "tokenizer.model")


def add_legacy_processor_files(out_dir: Path, base_model: str, base_revision: str) -> list[str]:
    if Path(base_model).is_dir():                       # tests: a local base model has no hub files
        return []
    from huggingface_hub import hf_hub_download

    added = []
    for name in LEGACY_PROCESSOR_FILES:
        if (out_dir / name).exists():
            continue
        try:
            src = hf_hub_download(base_model, name, revision=base_revision or None)
        except Exception as exc:  # noqa: BLE001 - a repo may not ship every legacy file
            log.warning("legacy file %s not available from %s: %s", name, base_model, exc)
            continue
        (out_dir / name).write_bytes(Path(src).read_bytes())
        added.append(name)
    return added


def backfill_legacy(target: str, store: Store | None = None) -> list[str]:
    """Add missing legacy processor files to an already exported folder (additive, never overwrites)."""
    st = store or Store()
    target = target.rstrip("/")
    card = json.loads(st.read_text(f"{target}/model_card.json") or "null")
    if not card:
        raise ValueError(f"{target} is not a complete export (no model_card.json)")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        missing = [n for n in LEGACY_PROCESSOR_FILES if not st.exists(f"{target}/{n}")]
        for n in missing:
            (tmp / n).unlink(missing_ok=True)
        added = add_legacy_processor_files(tmp, card["base_model"], card["base_revision"])
        for n in added:
            if n in missing:
                st.upload_file(tmp / n, f"{target}/{n}")
    log.info("backfilled %s into %s", [n for n in added if n in missing], target)
    return added


def verify(out_dir: Path, sb: dict) -> None:
    """The deploy side loads with AutoModel/AutoProcessor only: do exactly that and check scale and bias."""
    from transformers import AutoModel, AutoProcessor

    m = AutoModel.from_pretrained(str(out_dir))
    AutoProcessor.from_pretrained(str(out_dir))
    scale, bias = float(m.logit_scale.exp()), float(m.logit_bias)
    if not (math.isclose(scale, sb["logit_scale"], rel_tol=2e-3)
            and math.isclose(bias, sb["logit_bias"], rel_tol=2e-3, abs_tol=2e-3)):
        raise RuntimeError(f"reloaded scale/bias {scale:.4f}/{bias:.4f} != "
                           f"trained {sb['logit_scale']:.4f}/{sb['logit_bias']:.4f}")
    if any("lora_" in n for n, _ in m.named_parameters()):
        raise RuntimeError("saved model still contains LoRA parameters")
    log.info("verified: reloads with AutoModel/AutoProcessor, scale %.4f, bias %.4f, dtype %s", scale, bias,
             next(m.parameters()).dtype)


# --- main --------------------------------------------------------------------------------------------

def export(source: str, baseline: str, models_root: str, pipeline_job: str | None = None, min_gain: float = 0.0,
           max_regression: float = 0.02, dry_run: bool = False, store: Store | None = None,
           build_fn=build, verify_fn=verify, min_menu_top1: float = 0.0) -> dict:
    st = store or Store()
    source, models_root = source.rstrip("/"), models_root.rstrip("/")
    card = json.loads(st.read_text(f"{source}/model_card.json") or "null") or {}
    if not card or card.get("kind") != "siglip-lora-adapter":
        raise ValueError(f"{source} is not a LoRA training folder (model_card.json kind={card.get('kind')})")
    model_id = card["config"]["run_name"]
    new_test = card["test"]
    base_test = json.loads(st.read_text(f"{baseline.rstrip('/')}/model_card.json"))["test"]
    latest = json.loads(st.read_text(f"{models_root}/latest.json") or "null")
    target = f"{models_root}/{model_id}"

    ok, reasons = passes(new_test, base_test, latest, min_gain, max_regression, min_menu_top1)
    decision = {"model_id": model_id, "exported": False, "reasons": reasons, "uri": target,
                "thresholds": {"min_menu_top1": min_menu_top1, "min_gain": min_gain, "max_regression": max_regression},
                "test": brief(new_test)}
    if not ok:
        log.info("not exported: %s", "; ".join(reasons))
        return decision
    if st.exists(f"{target}/model_card.json"):
        log.info("%s already exists (complete); never overwritten", target)
        return {**decision, "reasons": ["already exported"]}
    if dry_run:
        log.info("dry run: would export %s to %s", source, target)
        return {**decision, "reasons": ["dry run"]}

    with tempfile.TemporaryDirectory() as tmp:
        run_dir, out_dir = Path(tmp) / "run", Path(tmp) / "out"
        run_dir.mkdir(), out_dir.mkdir()
        st.download_dir(source, run_dir, only=("adapter/", "scale_bias.json"))
        sb = build_fn(run_dir, out_dir, card["base_model"], card["base_revision"])
        verify_fn(out_dir, sb)
        files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "model_card.json")
        for p in files:
            st.upload_file(p, f"{target}/{p.relative_to(out_dir).as_posix()}")
        log.info("uploaded %d files to %s", len(files), target)

    exported_card = {**card, "kind": "siglip-merged", "source": source,
                     "export": {"merged": True, "dtype": "float16", "scale_bias_in_weights": True,
                                "logit_scale": sb["logit_scale"], "logit_bias": sb["logit_bias"],
                                "pipeline_job": pipeline_job, "exported_at": now()}}
    st.write_json(f"{target}/model_card.json", exported_card)                     # marks the folder complete
    st.write_json(f"{models_root}/latest.json", {
        "model_id": model_id, "uri": target, "source": source,
        "base_model": card["base_model"], "base_revision": card["base_revision"],
        "data_fingerprint": card.get("data", {}).get("fingerprint"),
        "test": brief(new_test), "baseline_test": brief(base_test),
        "pipeline_job": pipeline_job, "updated_at": now()})
    log.info("latest.json -> %s", model_id)
    return {**decision, "exported": True}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backfill-legacy", default="", help="only add missing legacy processor files to this export")
    p.add_argument("--source")
    p.add_argument("--baseline")
    p.add_argument("--models-root")
    p.add_argument("--pipeline-job", default=None)
    p.add_argument("--min-gain", type=float, default=0.0)
    p.add_argument("--max-regression", type=float, default=0.02)
    p.add_argument("--min-menu-top1", type=float, default=0.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--decision-out", default="")
    a = p.parse_args(argv)
    if a.backfill_legacy:
        print(json.dumps({"backfilled": backfill_legacy(a.backfill_legacy)}))
        return
    if not (a.source and a.baseline and a.models_root):
        p.error("--source, --baseline and --models-root are required")
    d = export(a.source, a.baseline, a.models_root, a.pipeline_job or None, a.min_gain, a.max_regression, a.dry_run,
               min_menu_top1=a.min_menu_top1)
    print(json.dumps(d))
    if a.decision_out:
        Path(a.decision_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.decision_out).write_text(json.dumps(d))


if __name__ == "__main__":
    main()
