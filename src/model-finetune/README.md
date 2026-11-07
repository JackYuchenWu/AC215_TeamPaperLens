# model-finetune

LoRA fine-tuning of the app's matcher, SigLIP 2 So400m (`google/siglip2-so400m-patch16-384`, the
revision the scorer serves), on dish photos from BD-Food33 and CNFOOD-241. It runs as a
**Vertex AI custom job** (serverless: one L4, billed per second, no VM to manage), tracked in
**Weights & Biases**. The same image runs locally and on the GPU VM.

## Method

- **What is trained.** LoRA adapters (rank 16, alpha 32, dropout 0.05) on the attention projections
  `q/k/v/out_proj` of every encoder layer of both towers (`--lora-target both`; `text` and
  `vision` adapt one tower, `none` evaluates zero-shot). The base weights stay frozen. SigLIP's
  logit scale and bias are also learned (fp32, own learning rate) because the app reads
  `P(match) = sigmoid(scale * cosine + bias)`.
- **Texts.** Exactly what the scorer receives in production: `a photo of {name}, a type of food.`
  in lower case. CNFOOD-241 photos are paired with their English or (half the time) Chinese name;
  BD-Food33 photos with one of their spellings.
- **Batches look like menus.** Each batch comes from one cuisine and holds 32 dishes x 2 photos,
  so the other dishes are the negatives, as on a real menu. 15% of the batches come from
  BD-Food33 so its 857 training photos are not drowned by 67k CNFOOD photos.
- **Loss.** SigLIP's sigmoid loss, extended to several positive photos per text: every photo-text
  pair of the batch is a yes/no decision (`finetune/loss.py`). Labels are built per text, so two
  classes with the same name can never be each other's negatives.
- **Data on Vertex.** The job downloads `gs://<bucket>/finetune/<v>` to local disk at start (about 4 GB, under a minute) and writes its outputs to `$AIP_MODEL_DIR` through the Cloud Storage mount.
- **Optimisation.** AdamW (lr 1e-4 for LoRA, 1e-3 for scale and bias), 5% warmup then cosine,
  bf16 autocast, gradient checkpointing, 2 epochs over the 68k training photos (about 2,100 steps of
  64 photos). Augmentation: random resized crop (scale 0.5 to 1), flip, mild colour jitter.
- **Model selection.** Every 500 steps on the validation split; the best step (mean 10-item menu
  top-1 over CNFOOD and BD-Food33) is evaluated once on test and saved.

## Evaluation (`finetune/evaluate.py`)

Per source and text language, on held-out photos:

| Metric | Meaning |
|---|---|
| `top1`, `top5` | photo vs every dish of that dataset (241 / 33 / 718 names) |
| `menu_top1`, `menu_top3`, `menu_mrr` | photo vs its dish + 9 random other dishes of the same cuisine: the app's situation |
| `menu_ece` | calibration of the per-item softmax shown in the app |
| `p_match_pos`, `p_match_neg`, `match_ece` | the sigmoid "is this the dish" probability for the true and a wrong dish, and its calibration |

The Chinese Food Caption test (720 MS2 photos, never trained on) guards against forgetting.

## Run it

One-time GCP setup (bucket, Artifact Registry, service account, W&B secret; see the script's
output for the Vertex L4 quota check):

```bash
make vertex-setup
printf '%s' "$WANDB_API_KEY" | gcloud secrets versions add wandb-api-key --project ac215-513523 --data-file=-
```

Data, image, runs:

```bash
make finetune-data && make finetune-data-upload    # shards -> gs://$GCS_BUCKET/finetune/v1
make vertex-image                                  # Cloud Build, tag = git commit
make vertex-baseline                               # zero-shot reference row (about 10 min)
make vertex-lora                                   # main run (about 2 h on one L4)
make vertex-lora-text                              # ablation: text tower only (faster)
make vertex-jobs                                   # status; logs: Vertex AI > Training > Custom jobs, or
gcloud ai custom-jobs stream-logs <JOB_ID> --region us-central1
```

`vertex/submit.sh <preset> [--flag value ...]` passes extra flags to the trainer (every field of
`finetune/config.py` is a flag, e.g. `--lora-r 32 --epochs 3`). The job spec of every submission is
kept in `vertex/jobs/<run>.yaml`. Outputs land in `gs://$GCS_BUCKET/finetune-runs/<run>/model/`:

| File | |
|---|---|
| `adapter/` | PEFT adapter (`adapter_config.json`, `adapter_model.safetensors`, ~30 MB) |
| `scale_bias.json` | learned logit scale and bias |
| `metrics.json` | zero-shot and per-eval validation results, training log, test results of the best step |
| `model_card.json` | base model + revision, LoRA config, data fingerprint, git commit of the image, W&B run URL |

`VERTEX_SPOT=true` uses Spot capacity; the trainer checkpoints every 500 steps and resumes from
`checkpoint/` when the job restarts.

**No Vertex L4 quota yet?** `make finetune-vm PRESET=lora` runs the same image on the GPU VM (it
stops the model server meanwhile). This is not serverless, so say so in the report.

**Serve the adapter.** `make adapter RUN=<run>` copies it to the VM and restarts the scorer with
`SCORER_ADAPTER`; the scorer merges the LoRA into the base weights at startup (no extra latency) and
reports the run in `/health`. `src/deployment/pull_adapter.sh --off` goes back to the base model.

## Local

```bash
make finetune-test     # unit + end-to-end tests on a tiny random SigLIP (CPU, no downloads)
make finetune-smoke    # 60 steps of SigLIP 2 base on the local GPU against data/finetune/v1
```

W&B logs offline locally unless `WANDB_API_KEY` is in `.env` (`wandb sync data/finetune-runs/wandb/...`).
