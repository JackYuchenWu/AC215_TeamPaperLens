# model-finetune

LoRA fine-tuning of the app's matcher, SigLIP 2 So400m (`google/siglip2-so400m-patch16-384`, the
revision the scorer serves), on dish photos from BD-Food33 and CNFOOD-241, tracked in
**Weights & Biases**. One container image runs in three places: a local NVIDIA GPU (how the
current adapter was trained), the project's L4 VM, and a Vertex AI custom job (scripts ready; our
first Vertex GPU quota request was rejected; a teammate's grant of 1 L4 in us-central1 now runs the jobs).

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

Data first (all routes): `make finetune-data` builds `data/finetune/v1` from `./Datasets`.

### Locally (any NVIDIA GPU with 8 GB or more)

```bash
bash src/model-finetune/run_local.sh baseline     # zero-shot row on the full test set (~5 min)
bash src/model-finetune/run_local.sh lora         # main run: both towers, 2 epochs
bash src/model-finetune/run_local.sh lora-text    # ablation: text tower only
```

(`make finetune-local PRESET=lora`.) Outputs go to `data/finetune-runs/<preset>-local/`. On the
8 GB RTX 5070 Laptop GPU: 7.7 GB used at batch 64, ~12 images/s, ~3.3 h for 2 epochs. Keep
`NUM_WORKERS` at 4 or less there (more loader processes exhausted Docker Desktop's 16 GB VM). An
interrupted run continues from its last checkpoint (every 500 steps) when started again.

### On the project's GPU VM (one L4, ~4x faster)

Only `gcloud compute ssh/scp` is needed: no Vertex AI, registry or bucket.

```bash
bash src/model-finetune/run_on_vm.sh push            # code + shards to the VM, builds the image there
bash src/model-finetune/run_on_vm.sh start lora      # stops the model server, trains detached
bash src/model-finetune/run_on_vm.sh logs lora-vm    # progress (safe to disconnect)
bash src/model-finetune/run_on_vm.sh fetch lora-vm   # outputs -> data/finetune-runs/lora-vm
bash src/model-finetune/run_on_vm.sh models-up       # restart vLLM + scorer (the demo)
```

### On Vertex AI (project ac215-513523, 1 L4 in us-central1)

The project has Vertex training quota for one L4 in us-central1, so run jobs one at a time.

```bash
gcloud storage rsync -r data/finetune/v1 gs://ac215-513523-dishmatch/finetune/v1   # once per data version
bash src/model-finetune/vertex/build_image.sh            # Cloud Build; BUILD=local builds here and pushes
VERTEX_SA=none bash src/model-finetune/vertex/submit.sh all      # baseline, lora, lora-text in ONE job
gcloud ai custom-jobs list --project ac215-513523 --region us-central1
```

`all` runs the three presets back to back inside one job, so nothing has to stay running on a
laptop to submit the next one and the 1-GPU quota is never exceeded. Results land in
`gs://ac215-513523-dishmatch/finetune-runs/<run>/model/{baseline,lora,lora-text}/`; the shards are
downloaded once and shared. Single presets (`baseline`, `lora`, `lora-text`) still work.

`VERTEX_SA=none` runs the job as Vertex AI's own custom-code service agent, which reads and writes
the project's buckets without a service account of ours. W&B then logs offline and the trainer copies
the log into the run's output folder; publish it with `wandb sync` (below). With the full setup
(`vertex/setup.sh`: service account plus the W&B key in Secret Manager) leave `VERTEX_SA` unset and
the jobs log to W&B online. Each submission's job spec is kept in `vertex/jobs/<run>.yaml`.

### Outputs

| File | |
|---|---|
| `adapter/` | PEFT adapter (`adapter_config.json`, `adapter_model.safetensors`, ~32 MB) |
| `scale_bias.json` | learned logit scale and bias |
| `metrics.json` | zero-shot and per-eval validation results, training log, test results of the best step |
| `model_card.json` | base model + revision, LoRA config, data fingerprint, git commit of the image, W&B run |

### Weights & Biases

Without `WANDB_API_KEY` the runs log offline: locally into `data/finetune-runs/wandb/`, on Vertex
into `gs://<bucket>/finetune-runs/<run>/model/wandb/`. To publish them:

```bash
gcloud storage cp -r gs://ac215-513523-dishmatch/finetune-runs/<run>/model data/finetune-runs/<run>   # Vertex runs
pip install wandb && wandb login
wandb sync --project dishmatch-siglip data/finetune-runs/<run>/wandb/offline-run-*
```

With the key in `.env`, `run_local.sh` and `run_on_vm.sh start` log online directly.

### Serve the model

The scorer serves a merged model, not a raw adapter. Export a run to
`gs://…/models/scorer/<model_id>/` (the pipeline's `export-scorer` step does this automatically),
then redeploy the Cloud Run scorer, which loads the model named in `models/scorer/latest.json`:

```bash
bash src/model-finetune/vertex/export_scorer.sh gs://ac215-513523-dishmatch/finetune-runs/<run>/model/<variant>
SKIP_BUILD=1 make cloudrun-scorer
```

## Tests

```bash
make finetune-test     # unit + end-to-end tests on a tiny random SigLIP (CPU, no downloads)
make finetune-smoke    # 60 steps of SigLIP 2 base on the local GPU against data/finetune/v1
```
