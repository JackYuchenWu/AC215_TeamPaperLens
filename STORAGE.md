# Cloud Storage layout

One bucket connects every piece: **`gs://ac215-513523-dishmatch`**

| Setting | Value |
|---|---|
| Project | `ac215-513523` |
| Region | `us-central1` (Vertex AI jobs, Vertex AI Pipelines and Cloud Run run here too) |
| Storage class | Standard |
| Access control | Uniform bucket-level access, not public |
| Soft delete | 7 days (a deleted object can be restored for a week) |

## Who owns what

| Folder | Written by | Read by |
|---|---|---|
| `raw/` | Data collection, once | Pipeline: prepare data |
| `finetune/` | Pipeline: prepare data | Pipeline: train |
| `finetune-runs/` | Vertex AI custom jobs (`src/model-finetune/vertex/submit.sh`) | Evaluation, export |
| `pipeline-runs/<run>/` | Pipeline: `baseline-zeroshot` and `lora-train` steps | Pipeline: `compare-and-promote` |
| `pipeline-root/`, `pipeline-staging/` | Vertex AI Pipelines (automatic) | Vertex AI Pipelines |
| `models/siglip-lora/<run>/` | Pipeline: `compare-and-promote`, only when the LoRA beats the baseline | Export (merge) step |
| `models/scorer/` | Export step (`merge_and_unload`, F13) | Cloud Run `dishmatch-scorer` and its deploy script |
| `models/reader/` | Cloud Run side, once (`cloudbuild-stage-reader.yaml`) | Cloud Run `dishmatch-reader` |

**A second bucket, `gs://ac215-513523-dishmatch-us-east4`,** holds only a copy of `models/reader/`
next to the GPU region (`src/deployment/cloudrun/mirror_reader.sh`); the reader streams from it
when it exists. It is a cache, never a source: write to the main bucket, then rerun the mirror
script. Measured on 2026-11-11 it made no difference to the reader's cold start (vLLM's streamer,
not the network, is the bottleneck), so it can be deleted without loss.

`pipeline-runs/<run>/<variant>/` and `models/siglip-lora/<run>/` hold the same files as
`finetune-runs/<run>/model/<variant>/` (F5–F8): the pipeline writes its training output under
`pipeline-runs/` and copies the promoted adapter (`adapter/`, `scale_bias.json`, `model_card.json`,
`metrics.json`) to `models/siglip-lora/<run>/`. The export step turns that adapter into the served
folder `models/scorer/<model_id>/`.

## Full tree

Sizes are from November 10. `→ F1` etc. point to the JSON formats below.

```
gs://ac215-513523-dishmatch/
│
├── raw/<data_version>/                              source datasets, never modified (v1: 10.6 GB)
│   ├── CNFOOD-241.zip                               10.5 GB
│   ├── BD-Food33/<class name>/<image>.jpg|.webp     33 class folders
│   └── chinese_food_caption/chinese_foods/...       captioned images (the "ccap" test set)
│
├── finetune/<data_version>/                         training data (v1: 4.8 GB; smoke: tiny copy for tests)
│   ├── manifest.json                                → F1  build settings, counts, sha256 of every file
│   ├── classes.json                                 → F2  the 992 classes and their names
│   ├── dropped.jsonl                                → F3  images removed by deduplication, one per line
│   └── shards/<split>-<nnnnn>.tar                   split = train | val | test, 2000 samples per shard (v1: 42 shards)
│       ├── <source>_<nnnnnnn>.jpg                   the image, longest side ≤ 448 px, JPEG quality 90
│       └── <source>_<nnnnnnn>.json                  → F4  label and origin of that image
│
├── finetune-runs/<run>/model/<variant>/             one folder per training variant
│   │                                                <run> e.g. all-vertex-v3; <variant> = baseline | lora | lora-text
│   ├── model_card.json                              → F5  what was trained, on what, and test results
│   ├── metrics.json                                 → F6  full training curves and evaluations
│   ├── scale_bias.json                              → F7  trained logit scale and bias
│   ├── adapter/                                     LoRA weights (lora and lora-text only; baseline has none)
│   │   ├── adapter_config.json                      → F8  written by PEFT
│   │   ├── adapter_model.safetensors                32 MB (lora) / 16 MB (lora-text)
│   │   └── README.md
│   └── wandb/offline-run-<YYYYMMDD_HHMMSS>-<wandb id>/   W&B offline logs: upload them with `wandb sync`
│       ├── run-<wandb id>.wandb
│       ├── files/output.log, files/requirements.txt
│       └── logs/debug.log, debug-core.log, debug-internal.log
│
├── pipeline-runs/<run>/<variant>/                   training output of a Vertex AI Pipelines run (same files as finetune-runs/)
├── pipeline-root/<project number>/<pipeline job>/<component>_<id>/
│                                                    Vertex AI Pipelines' own artifacts; never write here by hand
├── pipeline-staging/                                Vertex AI Pipelines' staging bucket; never write here by hand
│
└── models/                                          everything Cloud Run loads, plus the pipeline's promoted adapters
    ├── siglip-lora/<run>/                           adapter promoted by the pipeline (adapter/, scale_bias.json, model_card.json, metrics.json)
    ├── scorer/
    │   ├── latest.json                              → F9  newest scorer that passed evaluation
    │   └── <model_id>/                              one finished model; never overwritten
    │       ├── config.json                          → F10 written by save_pretrained
    │       ├── model.safetensors                    about 2.3 GB, float16, LoRA merged in, trained scale and bias inside
    │       ├── preprocessor_config.json             → F11 written by save_pretrained
    │       ├── processor_config.json                → F11 written by save_pretrained (transformers 5)
    │       ├── special_tokens_map.json              → F12 written by save_pretrained
    │       ├── tokenizer_config.json                → F12 written by save_pretrained
    │       ├── tokenizer.json                       34 MB, written by save_pretrained (don't edit)
    │       ├── tokenizer.model                      4 MB,  written by save_pretrained (don't edit)
    │       ├── chat_template.jinja                  written by save_pretrained, not used by the scorer
    │       └── model_card.json                      → F13 WRITTEN LAST: marks the folder as complete
    │
    └── reader/qwen3.5-9b/<hf revision>/             copy of Qwen/Qwen3.5-9B at c202236235762e1c871ad0ccb60c8ee5ba337b9a
        ├── model.safetensors-0000{1..4}-of-00004.safetensors    19.3 GB in total, bfloat16
        ├── model.safetensors.index.json             → F14 which weight is in which file
        ├── config.json, chat_template.jinja, preprocessor_config.json, video_preprocessor_config.json
        ├── tokenizer.json, tokenizer_config.json, vocab.json, merges.txt
        └── model_card.json                          → F15 WRITTEN LAST
```

### Names

| Name | Format | Example |
|---|---|---|
| `<data_version>` | `v<number>` | `v1` |
| `<run>` | free text, unique per training run | `all-vertex-v3` |
| `<variant>` | `baseline`, `lora` or `lora-text` | `lora` |
| `<model_id>` | `<run>-<variant>`, the same as `config.run_name` in the model card | `all-vertex-v3-lora` |
| `<hf revision>` | full 40-character Hugging Face commit | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |

## Rules for the hand-off (`models/scorer/`)

1. **Only export models that pass evaluation.** The evaluate step compares the new variant's `test` results with the baseline's (and with `latest.json`, if it exists).
2. **One new folder per model.** Never overwrite or delete a `models/scorer/<model_id>/` folder, because Cloud Run may be serving it.
3. **Write `model_card.json` last.** A folder without it is incomplete, and the deploy script skips it.
4. **Then update `latest.json`.** It is the only file in `models/scorer/` that is ever overwritten.
5. `latest.json` says which model is **ready**. Which model is **serving** is the Cloud Run setting `SCORER_MODEL_URI`:

   ```bash
   gcloud run services describe dishmatch-scorer --project ac215-513523 --region us-central1 --format="value(spec.template.spec.containers[0].env)"
   ```

### How to build `models/scorer/<model_id>/`

The Cloud Run scorer loads the folder with `AutoModel.from_pretrained(<dir>)` and
`AutoProcessor.from_pretrained(<dir>)` only, without `peft` and without a Hugging Face download.

1. Load `google/siglip2-so400m-patch16-384` at revision `dd658faac399427308559e2c3ac1e99cbe43845d` in float32.
2. Apply the adapter and merge it: `PeftModel.from_pretrained(base, "<run folder>/adapter").merge_and_unload()`.
3. Write the trained values from `scale_bias.json` (F7) into the model:
   `model.logit_scale` ← `log_logit_scale` and `model.logit_bias` ← `logit_bias`.
4. Save as float16: `model.half().save_pretrained(dir, safe_serialization=True)`.
5. Save the processor from the same base revision: `AutoProcessor.from_pretrained(base, revision=...).save_pretrained(dir)`.
6. Upload everything except `model_card.json`, then upload `model_card.json` (F13), then update `latest.json` (F9).

---

## JSON formats

All examples are real values from the bucket, shortened where marked. Every key shown is present in the real file.

### Shared object: evaluation result

`model_card.json`, `metrics.json` and `latest.json` report evaluations as a map from test set to this object.
Test set keys: `bd33/en`, `cnfood241/en`, `cnfood241/zh`, and `ccap/en` (test only, never trained on).

```json
{
  "n": 8514,
  "n_classes": 241,
  "top1": 0.8085506225041109,
  "top5": 0.9746300211416491,
  "menu_size": 10,
  "menu_top1": 0.9812074230678882,
  "menu_top3": 0.9983556495184402,
  "menu_mrr": 0.9899627504278666,
  "menu_ece": 0.0056270140352062984,
  "p_match_pos": 0.8671126961708069,
  "p_match_neg": 0.004594906233251095,
  "match_ece": 0.06414620401921324
}
```

| Field | Meaning |
|---|---|
| `n`, `n_classes` | Images and classes in the test set |
| `top1`, `top5` | Accuracy when choosing among all classes |
| `menu_size` | Size of the simulated menus (10, like the app) |
| `menu_top1`, `menu_top3`, `menu_mrr` | Accuracy and mean reciprocal rank when choosing within a 10-item menu |
| `menu_ece` | Calibration error of the menu choice (lower is better) |
| `p_match_pos`, `p_match_neg` | Average "is this the dish" probability for the right dish and for wrong dishes |
| `match_ece` | Calibration error of that probability (lower is better) |

### F1 `finetune/<data_version>/manifest.json`

Shortened: `files` has one entry per shard (43 in total), and `class_notes` has two.

```json
{
  "stage": "finetune-data",
  "ft_data_version": "v1",
  "created_at": "2026-11-07T20:24:10+00:00",
  "seconds": 718.4,
  "config_hash": "64f2c9bb87dd7ced",
  "naming_version": 2,
  "seed": 215,
  "inputs": {
    "datasets_dir": "/datasets",
    "cnfood241": "CNFOOD-241.zip",
    "cnfood241_zip_bytes": 10471861488,
    "bd33": "BD-Food33",
    "ccap": "chinese_food_caption/chinese_foods",
    "input_fingerprint": "8e9761c6ba4f56e878646be1b79576b6c0db16cc6050ce899b44c429a171cf4b"
  },
  "include_ccap": true,
  "cn_train_per_class": 300,
  "cn_val_per_class": 15,
  "cn_test_per_class": 40,
  "bd_split": [0.7, 0.15, 0.15],
  "bd_phash_distance": 6,
  "limit_per_class": 0,
  "min_side": 64,
  "max_side": 448,
  "jpeg_quality": 90,
  "shard_size": 2000,
  "n_classes": {"bd33": 33, "cnfood241": 241, "ccap": 718},
  "counts": {
    "train": {"bd33": 857, "cnfood241": 67374},
    "val": {"bd33": 174, "cnfood241": 3579},
    "test": {"bd33": 174, "cnfood241": 8514, "ccap": 720}
  },
  "dedupe": {
    "exact_duplicates_removed": 1127,
    "exact_cross_label_removed": 479,
    "bd_near_duplicates_removed": 31
  },
  "dropped": {
    "exact duplicate of a train image": 756,
    "exact duplicate of a val image": 97,
    "exact duplicate of a test image": 274,
    "exact duplicate with a different label": 479,
    "bd near-duplicate": 31
  },
  "class_notes": {
    "057": "english name 'steamed pork with rice powder' shared with another class; ..."
  },
  "files": {
    "classes.json": "d534cee32f659d64e36ceb245fb3649a86b2a23d58f72d576193e0395c68ee81",
    "shards/test-00000.tar": "150e203bb17fb5ff8fdb494ff37fbaae01693ddd77a57c364ced8197e21871af"
  }
}
```

`files` maps each file to its sha256. The data fingerprint in the model cards is computed from it.

### F2 `finetune/<data_version>/classes.json`

An array with one object per class (992 in v1). `id` is the `class_id` used in F4.

```json
[
  {
    "id": 0,
    "source": "bd33",
    "key": "Alu Vorta",
    "names_en": ["alu vorta", "alu bhorta"],
    "names_zh": [],
    "note": ""
  }
]
```

`source` is `bd33`, `cnfood241` or `ccap`. `names_zh` is filled for CNFOOD-241 classes.

### F3 `finetune/<data_version>/dropped.jsonl`

JSON Lines: one object per line, one line per removed image (1637 in v1).

```json
{"ref": "BD-Food33/Bhapa/bhapa_pitha_016.webp", "source": "bd33", "class_key": "Bhapa", "reason": "bd near-duplicate"}
```

`reason` is one of the keys of `dropped` in F1.

### F4 `shards/<split>-<nnnnn>.tar` → `<key>.json`

Each sample is a pair, `<key>.jpg` + `<key>.json`, with the same key (WebDataset style).

```json
{
  "class_id": 0,
  "size": [448, 252],
  "source": "bd33",
  "split": "test",
  "src": "BD-Food33/Alu Vorta/alu_bhorta_003.jpg",
  "src_sha256": "73cc1c2160d606a34889babc065547fd73094d0be8c5316cadd104cf38d9a9a2"
}
```

`size` is `[width, height]` after resizing. `src` is the path inside `raw/<data_version>/`.

### F5 `finetune-runs/<run>/model/<variant>/model_card.json`

Shortened: `test` has four entries (one per test set, each an evaluation result), and `config` holds
every training setting from `src/model-finetune/finetune/config.py` (about 40 keys).

```json
{
  "kind": "siglip-lora-adapter",
  "base_model": "google/siglip2-so400m-patch16-384",
  "base_revision": "dd658faac399427308559e2c3ac1e99cbe43845d",
  "lora": {
    "target": "both",
    "regex": "(vision_model|text_model)\\.encoder\\.layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|out_proj)",
    "r": 16,
    "alpha": 32,
    "dropout": 0.05
  },
  "text_template": "a photo of {}, a type of food.",
  "best_step": 2133,
  "params": {"trainable": 7962626, "total": 1144002228},
  "gpu": "NVIDIA L4",
  "data": {
    "fingerprint": "431d037a270482bc71a7d7ef414a186d40e73c9b0460ce813580bf7351ec7322",
    "ft_data_version": "v1",
    "config_hash": "64f2c9bb87dd7ced",
    "counts": {
      "train": {"bd33": 857, "cnfood241": 67374},
      "val": {"bd33": 174, "cnfood241": 3579},
      "test": {"bd33": 174, "cnfood241": 8514, "ccap": 720}
    },
    "input_fingerprint": "8e9761c6ba4f56e878646be1b79576b6c0db16cc6050ce899b44c429a171cf4b"
  },
  "config": {
    "data_dir": "gs://ac215-513523-dishmatch/finetune/v1",
    "output_dir": "/gcs/ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/lora",
    "run_name": "all-vertex-v3-lora",
    "model_id": "google/siglip2-so400m-patch16-384",
    "model_revision": "dd658faac399427308559e2c3ac1e99cbe43845d",
    "lora_target": "both",
    "epochs": 2.0,
    "lr": 0.0001,
    "seed": 215,
    "wandb_project": "dishmatch-siglip",
    "wandb_mode": "offline"
  },
  "code": {"git_sha": "48d6e8cb85a6-dirty4"},
  "test": {
    "cnfood241/en": {
      "n": 8514, "n_classes": 241, "top1": 0.8085506225041109, "top5": 0.9746300211416491,
      "menu_size": 10, "menu_top1": 0.9812074230678882, "menu_top3": 0.9983556495184402,
      "menu_mrr": 0.9899627504278666, "menu_ece": 0.0056270140352062984,
      "p_match_pos": 0.8671126961708069, "p_match_neg": 0.004594906233251095,
      "match_ece": 0.06414620401921324
    }
  },
  "wandb": {"url": null, "id": "dumi7r8e"},
  "created_at": "2026-11-08T04:11:18+00:00"
}
```

For `baseline`: `kind` is `"siglip-zero-shot-eval"`, `lora` is `null` and `best_step` is `0`.
`lora.target` is `"both"` for `lora` and `"text"` for `lora-text`.
`wandb.url` is `null` because the runs logged offline. After `wandb sync`, the runs are on wandb.ai under the same `id`.

### F6 `finetune-runs/<run>/model/<variant>/metrics.json`

Shortened: `val_history` has one entry per evaluation (every 500 steps, 6 for lora),
`train_log` has one entry per 20 steps (107 for lora), and each `results`/`test` map has an
evaluation result per test set.

```json
{
  "run_name": "all-vertex-v3-lora",
  "zero_shot_val": {
    "cnfood241/en": {"n": 3579, "n_classes": 241, "top1": 0.5236099469125454, "...": "evaluation result"}
  },
  "val_history": [
    {
      "step": 500,
      "score": 0.9821781271979266,
      "results": {
        "cnfood241/en": {"n": 3579, "n_classes": 241, "top1": 0.7507683710533669, "...": "evaluation result"}
      }
    }
  ],
  "train_log": [
    {
      "step": 20,
      "loss": 1.9109030961990356,
      "grad_norm": 7.432216644287109,
      "lr": 1.9811320754716984e-05,
      "logit_scale": 108.785888671875,
      "logit_bias": -15.935596466064453,
      "images_per_s": 10.729685840621539,
      "texts_per_batch": 32,
      "gpu_mem_gb": 7.16937984
    }
  ],
  "best_step": 2133,
  "best_val_score": 0.9872074650017824,
  "test": {
    "cnfood241/en": {"n": 8514, "n_classes": 241, "top1": 0.8085506225041109, "...": "evaluation result"}
  }
}
```

`score` is the validation score used to pick `best_step`. The `"..."` keys stand for the rest of the evaluation result and are not in the real file.

### F7 `finetune-runs/<run>/model/<variant>/scale_bias.json`

```json
{
  "logit_scale": 109.33989715576172,
  "log_logit_scale": 4.694461345672607,
  "logit_bias": -15.92624568939209
}
```

`logit_scale` = e^`log_logit_scale`. The model stores the log value, so the export writes `log_logit_scale` into `model.logit_scale`.

### F8 `finetune-runs/<run>/model/<variant>/adapter/adapter_config.json`

Written by PEFT 0.21.2. These are the fields that matter (the real file has about 45, most `null` or default):

```json
{
  "peft_type": "LORA",
  "peft_version": "0.21.2",
  "base_model_name_or_path": "google/siglip2-so400m-patch16-384",
  "auto_mapping": {
    "base_model_class": "SiglipModel",
    "parent_library": "transformers.models.siglip.modeling_siglip"
  },
  "target_modules": "(vision_model|text_model)\\.encoder\\.layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|out_proj)",
  "r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "bias": "none",
  "use_dora": false,
  "use_rslora": false,
  "inference_mode": true
}
```

### F9 `models/scorer/latest.json`

New. Written by the pipeline's export step, after the model folder is complete.

```json
{
  "model_id": "all-vertex-v3-lora",
  "uri": "gs://ac215-513523-dishmatch/models/scorer/all-vertex-v3-lora",
  "source": "gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/lora",
  "base_model": "google/siglip2-so400m-patch16-384",
  "base_revision": "dd658faac399427308559e2c3ac1e99cbe43845d",
  "data_fingerprint": "431d037a270482bc71a7d7ef414a186d40e73c9b0460ce813580bf7351ec7322",
  "test": {
    "bd33/en": {"top1": 1.0, "menu_top1": 1.0},
    "ccap/en": {"top1": 0.34444444444444444, "menu_top1": 0.8722222222222222},
    "cnfood241/en": {"top1": 0.8085506225041109, "menu_top1": 0.9812074230678882},
    "cnfood241/zh": {"top1": 0.8145407564012215, "menu_top1": 0.9815597838853652}
  },
  "baseline_test": {
    "bd33/en": {"top1": 0.8735632183908046, "menu_top1": 0.9367816091954023},
    "ccap/en": {"top1": 0.36944444444444446, "menu_top1": 0.8708333333333333},
    "cnfood241/en": {"top1": 0.5237256283767912, "menu_top1": 0.8911205073995772},
    "cnfood241/zh": {"top1": 0.5798684519614752, "menu_top1": 0.9130843316889828}
  },
  "pipeline_job": "dishmatch-siglip-finetune-20261110221343",
  "updated_at": "2026-11-10T22:30:00Z"
}
```

| Field | Meaning |
|---|---|
| `model_id`, `uri` | The model folder to deploy |
| `source` | The training folder it was exported from |
| `data_fingerprint` | `data.fingerprint` from the model card, to trace the training data |
| `test`, `baseline_test` | `top1` and `menu_top1` per test set, for the new model and for the zero-shot baseline, so anyone can see why it passed |
| `pipeline_job` | Vertex AI pipeline job that produced it, or `null` if it was exported by hand |
| `updated_at` | UTC time the pointer was written |

### F10 `models/scorer/<model_id>/config.json`

Written by `save_pretrained`, not by hand. This is the base model's config; the saved file contains
the same values plus defaults that transformers fills in, and records the float16 dtype.

```json
{
  "model_type": "siglip",
  "initializer_factor": 1.0,
  "text_config": {
    "model_type": "siglip_text_model",
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_attention_heads": 16,
    "num_hidden_layers": 27,
    "projection_size": 1152,
    "vocab_size": 256000
  },
  "vision_config": {
    "model_type": "siglip_vision_model",
    "hidden_size": 1152,
    "image_size": 384,
    "intermediate_size": 4304,
    "num_attention_heads": 16,
    "num_hidden_layers": 27
  },
  "transformers_version": "4.49.0.dev0"
}
```

### F11 `models/scorer/<model_id>/preprocessor_config.json` and `processor_config.json`

Both written by `save_pretrained` on the processor, not by hand. `preprocessor_config.json`:

```json
{
  "image_processor_type": "SiglipImageProcessor",
  "processor_class": "SiglipProcessor",
  "do_convert_rgb": null,
  "do_resize": true,
  "size": {"height": 384, "width": 384},
  "resample": 2,
  "do_rescale": true,
  "rescale_factor": 0.00392156862745098,
  "do_normalize": true,
  "image_mean": [0.5, 0.5, 0.5],
  "image_std": [0.5, 0.5, 0.5]
}
```

`processor_config.json` (written by transformers 5) holds the same image settings, nested:

```json
{
  "image_processor": {
    "image_processor_type": "SiglipImageProcessor",
    "do_convert_rgb": null,
    "do_resize": true,
    "size": {"height": 384, "width": 384},
    "resample": 2,
    "do_rescale": true,
    "rescale_factor": 0.00392156862745098,
    "do_normalize": true,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5]
  },
  "processor_class": "SiglipProcessor"
}
```

### F12 `models/scorer/<model_id>/special_tokens_map.json` and `tokenizer_config.json`

Both written by `save_pretrained` on the processor, not by hand. `tokenizer.json` (34 MB),
`tokenizer.model` (4 MB) and `chat_template.jinja` are written the same way and are not shown.
`special_tokens_map.json`:

```json
{
  "additional_special_tokens": ["<start_of_turn>", "<end_of_turn>"],
  "bos_token": {"content": "<bos>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false},
  "eos_token": {"content": "<eos>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false},
  "pad_token": {"content": "<pad>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false},
  "unk_token": {"content": "<unk>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false}
}
```

`tokenizer_config.json` as transformers 5.22 writes it. `max_length: 64` is SigLIP's text length:

```json
{
  "backend": "tokenizers",
  "tokenizer_class": "GemmaTokenizer",
  "processor_class": "SiglipProcessor",
  "bos_token": "<bos>",
  "eos_token": "<eos>",
  "pad_token": "<pad>",
  "unk_token": "<unk>",
  "mask_token": "<mask>",
  "extra_special_tokens": ["<start_of_turn>", "<end_of_turn>"],
  "do_lower_case": true,
  "max_length": 64,
  "model_max_length": 1000000000000000019884624838656,
  "model_input_names": ["input_ids"],
  "padding_side": "right",
  "pad_to_multiple_of": null,
  "pad_token_type_id": 0,
  "clean_up_tokenization_spaces": false,
  "spaces_between_special_tokens": false,
  "sp_model_kwargs": {},
  "use_default_system_prompt": false,
  "is_local": false,
  "local_files_only": false
}
```

### F13 `models/scorer/<model_id>/model_card.json`

The training model card (F5) copied unchanged, with `kind` replaced and two fields added.
Only the changed and added fields are shown here:

```json
{
  "kind": "siglip-merged",
  "source": "gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/lora",
  "export": {
    "merged": true,
    "dtype": "float16",
    "scale_bias_in_weights": true,
    "logit_scale": 109.33989715576172,
    "logit_bias": -15.92624568939209,
    "pipeline_job": "dishmatch-siglip-finetune-20261110221343",
    "exported_at": "2026-11-10T22:28:00Z"
  }
}
```

`export.logit_scale` and `export.logit_bias` repeat F7 so the scorer can check, after loading,
that the weights really contain the trained values.

### F14 `models/reader/qwen3.5-9b/<hf revision>/model.safetensors.index.json`

Copied from Hugging Face as is. Shortened: `weight_map` has 775 entries.

```json
{
  "metadata": {"total_size": 19306216416},
  "weight_map": {
    "lm_head.weight": "model.safetensors-00001-of-00004.safetensors",
    "model.language_model.embed_tokens.weight": "model.safetensors-00001-of-00004.safetensors"
  }
}
```

### F15 `models/reader/qwen3.5-9b/<hf revision>/model_card.json`

New. Written by the Cloud Run side after the copy finishes.

```json
{
  "kind": "reader",
  "hf_repo": "Qwen/Qwen3.5-9B",
  "hf_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
  "dtype": "bfloat16",
  "total_bytes": 19306216416,
  "serving": {
    "engine": "vllm",
    "served_model_name": "qwen3.5-9b",
    "quantization": "fp8",
    "max_model_len": 16384
  },
  "copied_at": "2026-11-11T00:00:00Z"
}
```

## Access

- Team members have `roles/storage.admin` on the project.
- The service account that the Vertex AI pipeline runs as needs write access to the bucket.
- Each Cloud Run service reads with its own service account, which gets read-only access to the bucket.
