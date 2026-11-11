# Experiment tracking with Weights & Biases (MS3)

Every fine-tuning run of the SigLIP 2 matcher is tracked in Weights & Biases.

- **W&B project:** [`wuzongmian-harvard-university/dishmatch-siglip`](https://forge.coreweave.com/wandb/wuzongmian-harvard-university/dishmatch-siglip).
  The project is private: ask the team for access, or see the screenshots below.
- **Training:** a serverless Vertex AI custom job, `all-vertex-v3` (job id `4074732445486809088`),
  on one NVIDIA L4 in project `ac215-513523`, us-central1.
- **Code:** `src/model-finetune` (trainer); `src/model-finetune/vertex/submit.sh all` (job).

## Runs

| W&B run | Run id | What it is | Steps | Throughput | Peak GPU memory |
|---|---|---|---|---|---|
| `all-vertex-v3-baseline` | `k3v90b8s` | zero-shot SigLIP 2 So400m, evaluation only | – | – | – |
| `all-vertex-v3-lora` | `dumi7r8e` | LoRA r=16 on both towers (served model) | 2,133 | 11 images/s | 7.2 GB |
| `all-vertex-v3-lora-text` | `j0to54aj` | LoRA r=16 on the text tower only (ablation) | 2,133 | 42 images/s | 3.6 GB |

## What is logged

| Group | Keys | When |
|---|---|---|
| Configuration | every training flag, the data manifest fingerprint (`431d037a2704`) and split counts, parameter counts (7.96M trainable of 1.14B), GPU, git commit of the image | run start |
| Training | `train/loss`, `train/grad_norm`, `train/lr`, `train/logit_scale`, `train/logit_bias`, `train/images_per_s`, `train/gpu_mem_gb`, `train/texts_per_batch` | every 20 steps |
| Validation | `val/<source>/<lang>/<metric>` for `top1`, `top5`, `menu_top1`, `menu_top3`, `menu_mrr`, `menu_ece`, `p_match_pos`, `p_match_neg`, `match_ece`; `val/selection_score` | step 0, every 500 steps, last step |
| Test | `test/<source>/<lang>/<metric>`, `best_step` (also in the run summary) | end of run |
| Artifacts | `siglip-lora-both`, `siglip-lora-text` (type `model`): the adapter, `scale_bias.json`, `model_card.json`, `metrics.json` | end of run |

`<source>` is `cnfood241`, `bd33` or `ccap` (the 720 MS2 photos). `<lang>` is `en`, or also `zh` for
CNFOOD-241.

## Screenshots

### Project overview: the three runs

![W&B project with the three runs](img/wandb_runs.png)

All three runs are finished, tagged by preset (`baseline`, `both`, `lora`, `vertex`, `data-v1`) and
listed with their configuration columns. The *Runtime* column shows how long the upload took, not
the training time. The real wall times are in the table above and in each run's `train/` charts.

### Training curves of the served run (`all-vertex-v3-lora`)

![Learning rate, loss, logit scale, throughput, gradient norm and GPU memory](img/wandb_training.png)

- **Learning rate:** 106 warmup steps, then cosine decay to 0 at step 2,133.
- **Loss:** the sigmoid loss falls from about 1.9 to about 0.5. It stays noisy because every batch is
  a new set of 32 dishes.
- **Logit scale:** learned as the run goes.
- **Throughput:** steady at about 11 images/s, with dips at the validation passes.
- **GPU memory:** 7.2 GB of the L4's 23 GB.

### Both LoRA runs side by side (training)

![Training curves of LoRA on both towers vs text tower only](img/wandb_train_compare.png)

The text-only run trains 4 times faster (about 42 against 11 images/s) with half the memory. It
raises the logit scale more, because only the text side can adapt.

### Validation: zero-shot vs LoRA on both towers vs text tower only

![Validation selection score, top-1, menu top-1 and calibration error](img/wandb_validation.png)

- **Zero-shot:** the red point at step 0.
- **Most of the gain comes by step 500:**
  - selection score: 0.914 to 0.982
  - CNFOOD English top-1: 0.52 to 0.75
  - P(match) calibration error on CNFOOD: 0.31 to under 0.1
- **Both towers stays on top:** LoRA on both towers ends above the text-only run on every metric.

## Results logged to W&B (test set)

| Top-1 on a 10-item menu | Zero-shot | LoRA, text tower | **LoRA, both towers** |
|---|---|---|---|
| CNFOOD-241, English names (8,514 photos) | 0.891 | 0.977 | **0.981** |
| CNFOOD-241, Chinese names | 0.913 | 0.979 | **0.982** |
| BD-Food33 (174 photos) | 0.937 | 1.000 | **1.000** |
| MS2 photos (720, never trained on) | 0.871 | 0.882 | 0.872 |

| Top-1 over all dishes | Zero-shot | LoRA, text tower | **LoRA, both towers** |
|---|---|---|---|
| CNFOOD-241 (241 dishes) | 0.524 | 0.788 | **0.809** |
| BD-Food33 (33 dishes) | 0.874 | 1.000 | **1.000** |

## How the runs reach W&B

The Vertex job ran under Vertex AI's own service agent, which cannot read Secret Manager. So the
trainer logged to W&B **offline**, and copied each run's log into its output folder on GCS:
`gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/<run>/wandb/`. The logs were then
uploaded with the trainer image, using the key from `.env`:

```bash
gcloud storage cp -r gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model data/finetune-runs/all-vertex-v3
bash src/model-finetune/sync_wandb.sh data/finetune-runs/all-vertex-v3
```

For live logging from the job, store the key in Secret Manager as `wandb-api-key`. Then run the job
with a service account that can read it (`vertex/setup.sh`), and submit without `VERTEX_SA=none`.
The trainer then reads `WANDB_API_KEY_SECRET` and logs online.
