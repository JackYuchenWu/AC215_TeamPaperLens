# ml-workflow: Vertex AI Pipeline

One pipeline automates the whole fine-tuning workflow, including the LoRA rank sweep. Each step
reuses one of the project's own containers.

```
prepare-data (8 CPU) ─► baseline-zeroshot (L4) ─► lora-rank-sweep: r=4 ─► r=8 ─► r=16 ─► r=32 (L4, one at a time) ─► select-best ─► export-scorer
```

| Step | Container | What it does |
|---|---|---|
| `prepare-data` | `finetune-data` (`python -m finetune_data.cloud`) | Downloads the raw datasets from `gs://…/raw/v1`, then decodes, deduplicates, splits and shards them. Writes to `gs://…/finetune/<version>`. Skips the work if that version was already built with the same configuration |
| `baseline-zeroshot` | `model-finetune` | Zero-shot evaluation of SigLIP 2 on the test set → `gs://…/finetune-runs/<run>/model/baseline/metrics.json` |
| `lora-rank-sweep` → `lora-train` | `model-finetune` | One LoRA run per rank in `lora_ranks` (alpha = 2 × rank), each trained and evaluated → `gs://…/finetune-runs/<run>/model/lora-r<rank>/` (adapter, metrics, model card, W&B log) |
| `select-best` | Python (`google-cloud-storage`) | Picks the rank with the best **validation** score. Logs every rank's validation and test metrics to the Vertex UI and writes `gs://…/finetune-runs/<run>/sweep_summary.json` |
| `export-scorer` | `model-finetune` (`python -m finetune.export`) | Merges the winner into a float16 model in `gs://…/models/scorer/<run>-lora-r<rank>/` (STORAGE.md format) and updates `models/scorer/latest.json` only if it passes every rule of the [promotion gate](#automation-and-the-promotion-gate) |

The GPU steps run one after another (`parallelismLimit: 1`), because the project has one L4. The
rank is chosen on validation, so the test numbers stay unbiased. Caching is on, so a rerun with the
same inputs skips the steps that already succeeded. Each GPU step retries up to 8 times, 10 min apart,
when us-central1 has no L4 free.

## Last full run

`dishmatch-siglip-finetune-20261111023433` (run `full-20261111-023432`): **succeeded** in 8 h 05 min.
prepare-data reused the cached dataset; each rank trained 1 epoch (1,067 steps) in about 2 h.

| Rank | Val score | CNFOOD menu top-1 | BD menu top-1 | MS2 photos | CNFOOD top-1 |
|---|---|---|---|---|---|
| zero-shot | 0.914 | 0.891 | 0.937 | 0.871 | 0.524 |
| 4 | 0.9815 | 0.971 | 1.000 | 0.871 | 0.743 |
| 8 | 0.9833 | 0.974 | 1.000 | 0.875 | 0.761 |
| 16 | 0.9848 | 0.977 | 1.000 | 0.864 | 0.780 |
| **32** | **0.9857** | **0.978** | 1.000 | 0.872 | **0.793** |

select-best chose rank 32. export-scorer did not publish it: it is below the served model
`all-vertex-v3-lora` (rank 16, 2 epochs, CNFOOD 0.981), so `latest.json` is unchanged.

## Run

```bash
bash src/ml-workflow/run.sh --smoke                  # 20 photos per class, ranks 4 and 8, 60 steps each
bash src/ml-workflow/run.sh                          # full: whole dataset, ranks 4,8,16,32, 1 epoch each (~8 h)
bash src/ml-workflow/run.sh --ranks 8,16 --epochs 2  # another sweep
bash src/ml-workflow/run.sh --compile-only   # regenerate pipeline.json only
```

`run.sh` builds a small submitter image with `kfp` and `google-cloud-aiplatform`, compiles
`pipeline.py` to `pipeline.json`, and submits it with your gcloud credentials. Nothing else runs
locally. Follow the run in the console under Vertex AI → Pipelines.

## Parameters

| Parameter | Default | |
|---|---|---|
| `raw_uri` | `gs://ac215-513523-dishmatch/raw/v1` | BD-Food33/, CNFOOD-241.zip, chinese_food_caption/ |
| `data_uri` | `gs://…/finetune/v1` (smoke: `finetune/smoke`) | dataset version to build or reuse |
| `lora_ranks` | `[4, 8, 16, 32]` | ranks to sweep; alpha = 2 × rank |
| `lora_target` | `both` | `both`, `text` or `vision` towers |
| `epochs`, `max_steps` | 1, 0 | training length per rank |
| `limit_per_class`, `eval_max_per_source` | 0, 0 | subsampling (smoke run) |
| `min_menu_top1`, `min_gain`, `max_regression` | 0.95, 0.0, 0.02 | the promotion gate; `run_pipeline.py` passes the values of `thresholds.json` |
| `raw_uri` version | `v1` | `--raw-version vN` trains on `gs://…/raw/vN` (what the new-data trigger passes) |

## Automation and the promotion gate

[`.github/workflows/ml-pipeline.yml`](../../.github/workflows/ml-pipeline.yml) runs the pipeline without a
person starting it. It also deploys a new model, but only when the model passes the gate.

| When | What happens |
|---|---|
| Any change under `src/finetune-data`, `src/model-finetune` or `src/ml-workflow` (push or pull request) | CI runs the unit tests of all three, and `validate` compiles the pipeline. A broken pipeline is caught before anything is submitted. |
| A push to `main` that changes the training code | The workflow builds the `finetune-data` and `model-finetune` images for that commit with Cloud Build, then submits the pipeline on them. The run is a smoke run by default; set the repository variable `ML_ON_CODE_CHANGE=full` for a full run. |
| Every day at 07:00 UTC: new data | `trigger.py new-data` looks for a complete `gs://…/raw/vN/` newer than the last training. A version counts once the upload has written `raw/vN/_COMPLETE`, so a half-uploaded dataset never starts a run. If it finds one, the workflow submits a full run on `raw/vN` and records it in `gs://…/pipeline-state/last_trained.json`, so the same data is not trained twice. |
| Every day at 07:00 UTC: new model | `trigger.py promotion` compares `models/scorer/latest.json` with the model the Cloud Run scorer serves. If they differ, it redeploys the scorer with the promoted model (`deploy_scorer.sh`). |
| By hand | Actions → ML pipeline → Run workflow. Choose `retrain` (smoke or full, the ranks, the raw version) or `promote`. |

A new model reaches users only through the gate: `export-scorer` writes `latest.json` only for a model
that passes, and the promote job only deploys what `latest.json` names.

### Validation thresholds

They are set in [`thresholds.json`](thresholds.json) and checked by `finetune.export.passes`. All of them
are measured on the held-out **test** split; the rank itself is chosen on the validation split.

| Rule | Metric | Threshold | Why |
|---|---|---|---|
| Absolute floor | menu top-1 on CNFOOD-241 and on BD-Food33 test menus (10 items each) | **≥ 0.95** (`min_menu_top1`) | Never serve a scorer that picks the wrong dish on more than 1 menu in 20 |
| Beat zero-shot | the same two metrics, against the zero-shot SigLIP 2 run in the same pipeline | **≥ zero-shot + 0.0** (`min_gain`) | Fine-tuning must help on both datasets |
| No regression on our own photos | menu top-1 on the 720 MS2 caption photos (`ccap/en`) | drop **≤ 0.02** (`max_regression`) | Fine-tuning must not hurt photos that look like the app's real input |
| Not worse than production | CNFOOD + BD menu top-1, against the model in `latest.json` | **≥ current** | A retrain on the same data must not replace a better model |

Every export writes its decision (passed or not, the reasons, the thresholds and the test metrics) to
the step output. It appears in the Vertex UI next to the per-rank metrics that `select-best` logs.
Example: in the last full run, rank 32 passed the floor and beat zero-shot. It was not published,
because it scored below the served `all-vertex-v3-lora` model.

## Requirements

- **Images:** `us-central1-docker.pkg.dev/ac215-513523/dishmatch/finetune-data:latest` and
  `…/model-finetune:latest`.
- **Raw data:** in `gs://ac215-513523-dishmatch/raw/v1`.
- **Service account:** pipeline steps run as the project's default compute service account. Set
  `PIPELINE_SA` to use another one. The submitting account needs **Service Account User** on that
  account:

```bash
gcloud iam service-accounts add-iam-policy-binding 155769169649-compute@developer.gserviceaccount.com \
  --project ac215-513523 --member user:<account> --role roles/iam.serviceAccountUser
```
