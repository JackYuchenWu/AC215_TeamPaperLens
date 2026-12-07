# finetune-data

Builds the dataset for fine-tuning the SigLIP 2 scorer (MS3) from the raw downloads in
`./Datasets`, and writes WebDataset tar shards that the Vertex AI job reads from GCS.

| Source | Input | Classes | Use |
|---|---|---|---|
| BD-Food33 | `Datasets/BD-Food33/<class>/` (1,236 web photos; jpg, webp, avif, png, gif, no extension) | 33 | train / val / test 70/15/15 per class |
| CNFOOD-241 | `Datasets/CNFOOD-241.zip`, read in place (no extraction needed) | 241 | train: 300 per class from the official train split; val: 15 more per class; test: 40 per class from the official val split |
| Chinese Food Caption | `Datasets/chinese_food_caption/chinese_foods/` (the 720 MS2 photos) | 718 | test only: checks that fine-tuning does not hurt the photos used since MS2 |

```bash
make finetune-data            # docker compose -f docker-compose.pipeline.yml --profile finetune run --rm finetune-data
make finetune-data-upload     # gcloud storage rsync data/finetune/v1 -> gs://$GCS_BUCKET/finetune/v1
```

## What it does

1. Decodes every selected file with Pillow (AVIF, WebP, GIF first frame, EXIF rotation,
   transparency on white), drops files that fail to decode or are smaller than 64 px, resizes to
   448 px on the long side and re-encodes as JPEG q90. 24 processes, about 2 minutes.
2. **Deduplicates with perceptual hashes.** BD-Food33 is scraped from the web: images within 6 bits
   are one group, which keeps one image (or none if the group spans classes). Across everything,
   identical hashes are merged, preferring test over val over train, so no test photo is also
   trained on; copies with different labels are dropped.
3. Splits, shuffles the training set and writes `shards/{train,val,test}-NNNNN.tar` (2,000 samples
   each, deterministic bytes: same input gives the same SHA-256).

## Class names

Every class keeps its English names (training and evaluation texts) and, for CNFOOD-241, its
Chinese name (half of the CNFOOD training texts use it, so the scorer also learns to read Chinese
menu items). BD-Food33 classes get two spellings when the folder and the file names differ
("alu vorta" / "alu bhorta", "pera sondesh" / "para sondesh"). The dataset's CSV gives two pairs
of different dishes the same English name; one of each is renamed from its Chinese name
(`CN_NAME_FIXES` in `sources.py`) and the stage refuses to run if two classes of a source ever share
a name again.

## Output (`data/finetune/<FT_DATA_VERSION>/`)

| File | Content |
|---|---|
| `shards/*.tar` | `<key>.jpg` + `<key>.json` (`class_id`, `source`, `split`, `src`, `src_sha256`, `size`) |
| `classes.json` | `id`, `source`, `key`, `names_en`, `names_zh`, `note` for all 992 classes |
| `dropped.jsonl` | every skipped input and why (decode error, duplicate, label conflict) |
| `manifest.json` | config + config hash, input fingerprint (SHA-256 over every source file used), counts per split and source, dedupe statistics, SHA-256 of every shard |

The stage skips itself when `manifest.json` matches the configuration (`FORCE=true` to redo). The
trainer copies the manifest's content fingerprint into each model card, so every adapter can be
traced to the exact shards it saw.

## Configuration

| Variable | Default | |
|---|---|---|
| `FT_DATA_VERSION` | `v1` | output folder name |
| `CN_TRAIN_PER_CLASS` / `CN_VAL_PER_CLASS` / `CN_TEST_PER_CLASS` | 300 / 15 / 40 | CNFOOD-241 sampling |
| `BD_SPLIT` | `0.70,0.15,0.15` | BD-Food33 train / val / test |
| `BD_PHASH_DISTANCE` | 6 | near-duplicate threshold (bits of a 64-bit pHash) |
| `MAX_SIDE`, `JPEG_QUALITY` | 448, 90 | stored image size (the model sees 384 px) |
| `LIMIT_PER_CLASS` | 0 | cap every class, for quick smoke runs |

Tests (synthetic images, no real data): `make finetune-test`.
