# MS3: fine-tuning the dish matcher — work log, 2026-11-07

Times are US Eastern (UTC−5). This log covers one working session, 2:30 pm to about midnight.

## Summary

- **Goal.** Fine-tune the app's photo-to-dish-name matcher, SigLIP 2 So400m, on Bangladeshi
  (BD-Food33) and Chinese (CNFOOD-241) dishes with LoRA, as a serverless Vertex AI training job,
  following the MS3 brief.
- **Outcome.** The LoRA model ran on a Vertex AI L4 in project `ac215-513523` and finished at
  11:11 pm. On held-out CNFOOD-241 photos, top-1 accuracy over all 241 dishes rose from **0.524 to
  0.809**. On a 10-item menu, which is the app's situation, it rose from **0.891 to 0.981**.
  BD-Food33 reached **1.000** on its 174 test photos. The 720 MS2 photos, which were never trained
  on, stayed flat on the menu metric (0.871 → 0.872).
- **Built.** The new data stage `src/finetune-data` and trainer `src/model-finetune`, three ways to
  run training (local GPU, project VM, Vertex AI), and adapter loading in the scorer. Both
  containers' tests pass (16 in total).
- **Ablation.** Adapting only the text tower got most of the gain (CNFOOD menu-10 0.977 against 0.981)
  at 4 times the training speed. The whole Vertex job finished at 12:17 am.
- **Still open.** The W&B upload, serving the adapter on the VM, and committing the code. See the last
  section.

## 1. Decisions

| Topic | Decision |
|---|---|
| Model | `google/siglip2-so400m-patch16-384` at the revision the scorer serves (`dd658faa…`) |
| Method | LoRA r=16, alpha 32, dropout 0.05 on q/k/v/out projections of every encoder layer of both towers; base frozen; SigLIP's logit scale and bias also learned |
| Data | CNFOOD-241: 300 train + 15 val photos per class from the official train split, 40 test per class from the official val split. BD-Food33: 70/15/15 per class. The 720 MS2 photos: test only |
| Texts | the serving template `a photo of {name}, a type of food.`, lower case; CNFOOD uses the English or Chinese name 50/50; BD uses English or romanised names (no Bengali script) |
| Runs | zero-shot baseline, LoRA on both towers (main), LoRA on the text tower only (ablation) |
| Tracking | Weights & Biases, project `dishmatch-siglip` |

## 2. Dataset build (`src/finetune-data`)

Reads `./Datasets` directly, including the 10 GB CNFOOD zip without extracting it. It decodes every
format (jpg, webp, avif, png, gif, files without an extension), resizes to 448 px and writes
WebDataset tar shards plus a manifest.

| Split | CNFOOD-241 | BD-Food33 | MS2 photos | Total |
|---|---|---|---|---|
| train | 67,374 | 857 | – | 68,231 |
| val | 3,579 | 174 | – | 3,753 |
| test | 8,514 | 174 | 720 | 9,408 |

The 992 classes break down as 241 CNFOOD + 33 BD + 718 caption classes. The shards total 4.2 GB.
The data fingerprint is `431d037a2704`, and building takes 12 minutes on 24 cores.

**Problems found in the data and fixed:**

- **Duplicates (perceptual hash).**
  - 274 training photos were exact copies of test photos, and 97 of validation photos. All of
    these were removed from training.
  - 479 copies carried conflicting labels and were dropped.
  - 756 duplicate training copies and 31 BD near-duplicates were removed.
- **Shared English names.** The CNFOOD CSV gives two pairs of different dishes the same English
  name. 粉蒸排骨 and 粉蒸肉 were both "steamed pork with rice powder". 鸡丝 and 手撕鸡 were both
  "shredded chicken". Classes 057 and 229 were renamed from their Chinese names, and the stage now
  refuses to run if two classes of a source share a name.
- **Class 240.** It was checked against its photos: it is claypot rice (煲仔饭), matching the CSV.
- **BD spellings.** BD-Food33 folder names and file names spell some dishes differently, such as
  "alu vorta" and "alu bhorta". Both spellings are used as training texts.

## 3. Trainer (`src/model-finetune`)

- **Batches.** Each batch takes 32 dishes × 2 photos from one cuisine, so the other dishes act as
  menu-like negatives. 15% of batches come from BD-Food33.
- **Loss.** The SigLIP sigmoid loss, extended to several positive photos per text. Labels are built
  per text, so two classes with the same name can never be each other's negatives.
- **Optimisation.** AdamW, with lr 1e-4 for LoRA and 1e-3 for scale and bias. 5% warmup then
  cosine, bf16 with gradient checkpointing, and 2 epochs (2,133 steps of 64 photos).
- **Evaluation.** Each source is scored on top-1, top-5, 10-item menu top-1 and MRR, plus
  calibration of P(choice) and P(match), with English and Chinese texts for CNFOOD. The best
  validation step is kept and evaluated once on test.
- **Outputs.** `adapter/` (PEFT, about 32 MB), `scale_bias.json`, `metrics.json`, and
  `model_card.json`. The model card records the base revision, data fingerprint, git commit and
  configuration.
- **Robustness.** A checkpoint every 500 steps lets a run resume after preemption. The trainer
  fails within seconds if a Vertex machine can't see its GPU, and it reuses a dataset already
  downloaded inside the same job.
- **Tests.** 10 tests use a tiny random SigLIP on CPU, covering the LoRA tower selection, the loss,
  the sampler, the metrics, the CPU training runs, resume and the offline W&B log. The data stage
  has 6 more.

The **scorer** (`src/model-server/scorer`) gained `SCORER_ADAPTER`. It merges the LoRA into the base
weights at startup, so latency doesn't change, uses the learned scale and bias, and reports the run
in `/health`. This was verified on the laptop GPU with a short training run.

## 4. Where it ran: timeline

| Time | Event |
|---|---|
| ~2:30 pm | Reviewed branch `v2` (Qwen3.5-9B reader, SigLIP 2 scorer, frontend) and the MS3 brief; plan agreed |
| 3:00 pm | First dataset build finished (15 min) |
| 3:10 pm | C: drive almost full: Docker's disk moved to E:, unrelated images and cache removed |
| 3:24 pm | Dataset rebuilt with the two CNFOOD name fixes (12 min) |
| 3:39 pm | Laptop GPU smoke test: SigLIP 2 base, 60 steps, trains, evaluates and saves an adapter |
| 3:45 pm | First So400m run at batch 32 crashed Docker's 16 GB VM; a batch-8 run worked and the scorer served its adapter |
| ~3:55 pm | Vertex AI L4 quota request **rejected**. Added `run_local.sh` (laptop GPU) and `run_on_vm.sh` (the project's L4 VM, needs only `gcloud compute ssh/scp`) |
| 4:05 pm | Memory test: So400m at batch 32 fits (5.3 GB, 12 images/s); the crash came from too many data workers. Now 4 training workers and at most 2 for evaluation |
| 4:10 pm | Local zero-shot baseline done; local LoRA run started at about 12 images/s (stopped later in favour of Vertex) |
| evening | A teammate obtained **1 L4 for Vertex custom training in us-central1**, in project `ac215-513523` |
| ~6:00 pm | Installed gcloud and signed in as `wuzongmian@gmail.com`. The account could submit Vertex jobs and write objects, but not create service accounts, grant roles or run Cloud Build |
| 6:20 pm | Took a route that fits those permissions: created bucket `gs://ac215-513523-dishmatch` and Artifact Registry repo `dishmatch` (us-central1), uploaded the 4.4 GB of shards, built the image locally and pushed it. Jobs run as Vertex's own service agent (`VERTEX_SA=none`); W&B logs offline into the job output |
| 6:29 pm | First Vertex job rejected: an empty environment variable (`WANDB_ENTITY`). Fixed |
| 6:51 pm | Switched to **one job that runs all three runs back to back** (`submit.sh all`), so the 1-GPU quota is never exceeded and no laptop needs to stay on |
| 6:56 pm | Job failed: the data download doubled the folder prefix. Fixed and tested against the real bucket |
| 7:00 pm | Job ran on **CPU**: Vertex mounts the NVIDIA driver at `/usr/local/nvidia`, which the slim image did not look in. Found with a diagnostic job; fixed with `LD_LIBRARY_PATH` in the Dockerfile, and the trainer now fails fast without a GPU |
| 7:18 pm | Final job `all-vertex-v3` (job id `4074732445486809088`) submitted; GPU confirmed: NVIDIA L4, driver 580, 23 GB |
| 7:28 pm | Baseline finished (6 min) |
| 11:11 pm | **LoRA (both towers) finished**: 2,133 steps at 11 images/s, 3 h 42 min |
| 12:17 am | **Text-only LoRA finished** (42 images/s, 1 h 6 min; the image tower needs no gradients); job `all-vertex-v3` succeeded |

## 5. Results

The test set is held out from training. The run is `all-vertex-v3` on the Vertex AI L4. Each LoRA
run is evaluated at its best validation step: 2,133 for both towers, 1,500 for the text tower only.
"Menu-10" is a 10-item menu made of the true dish plus 9 random other dishes of the same cuisine.

Top-1 over all dishes of the dataset:

| Test set | Photos | Zero-shot | LoRA, text tower | **LoRA, both towers** |
|---|---|---|---|---|
| CNFOOD-241, English names | 8,514 | 0.524 | 0.788 | **0.809** |
| CNFOOD-241, Chinese names | 8,514 | 0.580 | 0.800 | **0.815** |
| BD-Food33 | 174 | 0.874 | 1.000 | **1.000** |
| MS2 photos (never trained on) | 720 | 0.369 | 0.349 | 0.344 |

Top-1 on a 10-item menu (the app's situation):

| Test set | Zero-shot | LoRA, text tower | **LoRA, both towers** |
|---|---|---|---|
| CNFOOD-241, English names | 0.891 | 0.977 | **0.981** |
| CNFOOD-241, Chinese names | 0.913 | 0.979 | **0.982** |
| BD-Food33 | 0.937 | 1.000 | **1.000** |
| MS2 photos | 0.871 | 0.882 | 0.872 |

Calibration of P(match), the app's "is this the dish" probability. The first figure is the mean for
the true dish / a wrong dish; ECE is the calibration error, where lower is better.

| Test set | Zero-shot | LoRA, text tower | LoRA, both towers |
|---|---|---|---|
| CNFOOD-241, English names | 0.37 / 0.00, ECE 0.314 | 0.84 / 0.01, ECE 0.078 | 0.87 / 0.00, ECE 0.064 |
| BD-Food33 | 0.45 / 0.00, ECE 0.273 | 0.98 / 0.00, ECE 0.008 | 0.98 / 0.00, ECE 0.008 |
| MS2 photos | 0.57 / 0.01, ECE 0.209 | 0.73 / 0.01, ECE 0.129 | 0.73 / 0.01, ECE 0.125 |

**Validation selection score** (mean menu-10 top-1 over CNFOOD and BD):

| Step | LoRA, both towers | LoRA, text tower only |
|---|---|---|
| 0 | 0.9136 | 0.9136 |
| 500 | 0.9822 | 0.9812 |
| 1,000 | 0.9865 | 0.9830 |
| 1,500 | 0.9865 | 0.9853 (best) |
| 2,000 | 0.9869 | 0.9851 |
| 2,133 | 0.9872 (best) | 0.9850 |

**Reading.**

- **Fine-tuning works on both cuisines.** On the app's real task, picking from a 10-item menu,
  CNFOOD errors fall from about 11% to about 2%, and BD-Food33 has no errors left. The
  true-match probability also becomes much more confident, which matters for the app's confidence
  bands.
- **The MS2 photos barely move.** They are recipe-site photos of English-named dishes:
  menu-10 accuracy holds and top-1 over all 718 captions drops 2.5 points. That is a mild
  narrowing, not forgetting.
- **Caveats.** BD-Food33 has only 174 test photos and is web-scraped, so its 1.000 is optimistic.
  Most of the gain came in the first 500 steps.
- **Text tower only.** Adapting only the text tower gets about 90% of the gain: CNFOOD top-1 0.788
  against 0.809, menu-10 0.977 against 0.981. It is slightly better on the MS2 photos (menu-10
  0.882) and trains 4 times faster with half the GPU memory. Both towers is the best model; the
  text-only adapter (16 MB) is a cheap alternative.
- **Which adapter to serve.** `lora` (both towers): best on both target cuisines and the best
  calibrated.

**Speed and cost.**

| Run | Wall time on 1 L4 | Throughput | Peak GPU memory |
|---|---|---|---|
| Zero-shot baseline (9,408 test images) | 6 min | about 35 images/s evaluated | |
| LoRA, both towers (2,133 steps) | 3 h 42 min | 11 images/s | 7.2 GB |
| LoRA, text tower (2,133 steps) | 1 h 6 min | 42 images/s | 3.7 GB |
| Whole job, including startup and image pull | 5 h | | |

The L4 trains about as fast as the 8 GB laptop GPU (12 images/s); its advantage is 24 GB of memory,
of which the runs used under a third, so larger batches or no gradient checkpointing would speed up
the next run.

### Rank sweep: Vertex AI Pipeline, 2026-11-11

Pipeline `dishmatch-siglip-finetune-20261111023433` (run `full-20261111-023432`) ran from 02:34 to
10:40 UTC (8 h 05 min). prepare-data reused the cached dataset, the baseline took 11 min, and each
rank took about 1 h 57 min on one L4 (1 epoch, 1,067 steps, 11 images/s). Outputs are in
`gs://ac215-513523-dishmatch/finetune-runs/full-20261111-023432/`.

| Rank | Val score | CNFOOD menu top-1 | BD menu top-1 | MS2 photos | CNFOOD top-1 |
|---|---|---|---|---|---|
| zero-shot | 0.914 | 0.891 | 0.937 | 0.871 | 0.524 |
| 4 | 0.9815 | 0.971 | 1.000 | 0.871 | 0.743 |
| 8 | 0.9833 | 0.974 | 1.000 | 0.875 | 0.761 |
| 16 | 0.9848 | 0.977 | 1.000 | 0.864 | 0.780 |
| **32** | **0.9857** | **0.978** | 1.000 | 0.872 | **0.793** |

Rank 32 was selected on validation. The export step did not publish it, because it is below the
served 2-epoch rank-16 model `all-vertex-v3-lora` on CNFOOD (0.978 against 0.981). The five runs
are synced to W&B (`full-20261111-023432-*`).

**Comparing with the first runs.** The sweep trains half as long as `all-vertex-v3` (1 epoch, 1,067
steps, against 2 epochs, 2,133 steps), so its numbers are not directly comparable with the table above.
CNFOOD English top-1 over all 241 dishes:

| Run | Towers | Rank | Training | CNFOOD top-1 |
|---|---|---|---|---|
| `all-vertex-v3-lora` | both | 16 | 2 epochs | **0.809** |
| `all-vertex-v3-lora-text` | text only | 16 | 2 epochs (best at step 1,500) | 0.788 |
| `full-20261111-023432-lora-r16` | both | 16 | 1 epoch | 0.780 |
| `full-20261111-023432-lora-r32` | both | 32 | 1 epoch | 0.793 |

At the same rank, the second epoch adds about 3 points (0.780 to 0.809). The 1-epoch both-tower run
is just below the 2-epoch text-tower run (0.780 against 0.788), so training length matters more than
the choice of towers or the rank. Compared at the same length, both towers beat text only (0.809
against 0.788).

## 6. Local machine housekeeping

- **Docker disk moved.** Docker Desktop's 96 GB data disk moved from C: (2 GB free) to
  `E:\DockerDesktop` through the `CustomWslDistroDir` setting. Docker came back with every image,
  volume and container.
- **Docker cleanup.** Removed 7 stopped containers and 10 images from other projects, and about
  48 GB of build cache. Running containers and the 3 volumes were left alone.
- **Ignore rules.** `Datasets/` (10 GB of raw downloads) is now git- and Docker-ignored.

## 7. Files added or changed

| Path | What |
|---|---|
| `src/finetune-data/` | new: dataset build (sources, decoding, dedupe, splits, shards, manifest) + tests + README |
| `src/model-finetune/finetune/` | new: config, data and sampler, loss, model and LoRA, evaluation, training loop, GCS download, Secret Manager |
| `src/model-finetune/tests/` | new: 10 tests on a tiny random SigLIP |
| `src/model-finetune/Dockerfile`, `pyproject.toml` | new: CUDA 12.8 PyTorch image; NVIDIA driver path for Vertex |
| `src/model-finetune/run_local.sh`, `run_on_vm.sh` | new: train on a local GPU or the project's L4 VM |
| `src/model-finetune/vertex/` | new: `setup.sh`, `build_image.sh`, `cloudbuild.yaml`, `submit.sh` (presets baseline, lora, lora-text, all); `jobs/` keeps every submitted job spec |
| `src/model-server/scorer/server.py`, `pyproject.toml`, `docker-compose.yml`, `.env.example` | adapter support (`SCORER_ADAPTER`, mounted from `/opt/dishmatch/adapters` on the VM) |
| `src/deployment/pull_adapter.sh` | new: install an adapter on the VM from a local folder or a VM run |
| `docker-compose.pipeline.yml` | services `finetune-data` and `model-finetune` (profile `finetune`) |
| `Makefile`, `.env.example` | fine-tuning targets and settings (`FT_DATA_VERSION`, `VERTEX_*`, `GCS_BUCKET`, `WANDB_*`) |
| `README.md`, `PLAN_V2.md` (section 13) | documentation of the fine-tuning work |
| `.gitignore`, `.dockerignore`, `src/.gcloudignore` | ignore `Datasets/`, Cloud Build context |

## 8. How to reproduce

```bash
# data (local, once)
docker compose -f docker-compose.pipeline.yml --profile finetune run --rm finetune-data
gcloud storage rsync -r data/finetune/v1 gs://ac215-513523-dishmatch/finetune/v1

# image (local build + push; Cloud Build needs the cloudbuild.builds.editor role)
BUILD=local bash src/model-finetune/vertex/build_image.sh

# all three runs in one Vertex job (1 L4, us-central1)
VERTEX_SA=none bash src/model-finetune/vertex/submit.sh all
gcloud ai custom-jobs list --project ac215-513523 --region us-central1

# results
gcloud storage cp -r gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model data/finetune-runs/all-vertex-v3
```

Alternatives without Vertex: `bash src/model-finetune/run_local.sh lora` (any NVIDIA GPU with 8 GB
or more, about 3.5 h on a laptop), or `bash src/model-finetune/run_on_vm.sh push` then
`start lora` (the project's L4 VM).

## 9. Open items

1. **Results downloaded.** All three runs are in `data/finetune-runs/all-vertex-v3/{baseline,lora,lora-text}`
   (git-ignored) and in `gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/`.
2. **W&B.** Done: the three `all-vertex-v3` runs and the five rank-sweep runs are synced.
3. **Serve the adapter.** Run `bash src/deployment/pull_adapter.sh data/finetune-runs/all-vertex-v3/lora`
   from an account with access to the VM; `wuzongmian@gmail.com` cannot reach Compute. Then add
   `SCORER_ADAPTER=/adapters/lora` to `src/model-server/.env` so redeploys keep it. After switching,
   recalibrate the confidence bands, because the learned scale and bias changed.
4. **Commit.** All the fine-tuning code is uncommitted, so the image tags end in `-dirty4`. Commit
   it, without co-author or tool attribution per the repo convention. Push to the `milestone3`
   branch and submit the commit hash on Canvas by 11/12.
5. **Optional permissions.** For Cloud Build and online W&B from Vertex jobs (Secret Manager), the
   training account needs Cloud Build Editor, Service Account Admin and User, and Project IAM
   Admin. Then `vertex/setup.sh` and `submit.sh` without `VERTEX_SA=none` work as designed.
6. **Housekeeping.**
   - Delete the old copy of the Docker disk on C:
     (`%LOCALAPPDATA%\Docker\wsl\disk\docker_data.vhdx`, 96 GB).
   - Decide whether to remove the Docker volume `dishmatch_model_cache`. It is in use by the old MS2
     API container.
7. **MS3 items outside this work.** The Vertex AI pipeline ran (see the rank sweep in §5). Cloud Run
   deployment is still blocked on `run.googleapis.com` and `roles/run.admin`.
