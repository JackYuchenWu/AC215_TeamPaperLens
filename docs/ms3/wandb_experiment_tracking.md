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

## LoRA rank sweep (Vertex AI Pipeline)

The pipeline run `dishmatch-siglip-finetune-20261111023433` trained one LoRA per rank on both towers,
1 epoch each (1,067 steps), alpha = 2 × rank, on one L4. All five runs are synced to the same project,
tagged `pipeline` and the variant name.

| W&B run | Run id | Trainable params | Val score | CNFOOD menu top-1 | BD menu top-1 | MS2 photos | CNFOOD top-1 |
|---|---|---|---|---|---|---|---|
| `full-20261111-023432-baseline` | `clc0w1ks` | 0 | 0.914 | 0.891 | 0.937 | 0.871 | 0.524 |
| `full-20261111-023432-lora-r4` | `f7wzvz29` | 2.0M | 0.9815 | 0.971 | 1.000 | 0.871 | 0.743 |
| `full-20261111-023432-lora-r8` | `bexf6qcj` | 4.0M | 0.9833 | 0.974 | 1.000 | 0.875 | 0.761 |
| `full-20261111-023432-lora-r16` | `pxcxgw01` | 8.0M | 0.9848 | 0.977 | 1.000 | 0.864 | 0.780 |
| **`full-20261111-023432-lora-r32`** | `x89q5jgs` | 15.9M | **0.9857** | **0.978** | 1.000 | 0.872 | **0.793** |

![W&B: test metrics of the five sweep runs](img/wandb_sweep_test.png)

The five sweep runs, filtered by `full-2026`. Test CNFOOD top-1 and menu top-1, MS2-photo menu
top-1 and BD menu top-1. Each bar is one run (baseline, r4, r8, r16, r32).

![W&B: training loss and validation score of the sweep runs](img/wandb_sweep_curves.png)

Training loss and validation selection score over the 1,067 steps. The ranks overlap almost
completely: all reach about 0.98 by step 500.

- **Effect of rank:** accuracy rises slowly with rank; rank 4 already gets most of the gain over
  zero-shot. All ranks train at the same speed (about 11 images/s), because the frozen So400m
  forward and backward passes dominate.
- **Selected:** rank 32, on the validation score.
- **Served:** still `all-vertex-v3-lora` (rank 16, 2 epochs). The 1-epoch rank-32 model scores
  slightly lower on CNFOOD (0.978 against 0.981), so the export step kept the current model.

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

### All 8 runs: CNFOOD validation top-1 and the runs table

![CNFOOD validation top-1 for all 8 runs](img/wandb_val_all_runs.png)

Zero-shot is the red point at step 0 (0.52). Blue: the first runs (2 epochs; dark = both towers, light = text only). Orange: the rank sweep (1 epoch; light to dark = r4 to r32).

![W&B runs table with test metrics](img/wandb_runs_table_all.png)

Test columns, left to right: CNFOOD-241 menu top-1, BD-Food33 menu top-1, MS2-photo menu top-1, CNFOOD-241 top-1; then the LoRA target and rank.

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
# the rank sweep: only the wandb/ folders are needed
for v in baseline lora-r4 lora-r8 lora-r16 lora-r32; do
  gcloud storage cp -r gs://ac215-513523-dishmatch/finetune-runs/full-20261111-023432/model/$v/wandb data/finetune-runs/sweep/$v/
done
bash src/model-finetune/sync_wandb.sh data/finetune-runs/sweep
```

For live logging from the job, store the key in Secret Manager as `wandb-api-key`. Then run the job
with a service account that can read it (`vertex/setup.sh`), and submit without `VERTEX_SA=none`.
The trainer then reads `WANDB_API_KEY_SECRET` and logs online.
