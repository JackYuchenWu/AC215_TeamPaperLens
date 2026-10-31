# data-collector

Ingests the **Chinese Food Caption** dataset (`zmao/chinese_food_caption`, 720 JPEGs whose
filename is the caption) into a versioned raw snapshot.

```
data/raw/<DATA_VERSION>/
├── images/img_0000.jpg ...     copied originals
├── records.jsonl               {id, file, source_file, caption, dish_name}
└── manifest.json               dataset id + URL, archive SHA-256, per-file SHA-256, config hash
```

* `caption` follows the dataset's own loading script (filename stem, `-` to space, stray numbers removed).
* `dish_name` is a menu-friendly form of the caption (recipe-site words such as "recipe",
  "authentic", "best" removed; title case; at most 6 words). The processor prints these on
  the synthetic menus and the trainer uses them as the ground-truth label.

The archive is expected at `data/chinese_food_caption.tar.gz` (already downloaded). If it is
missing, the collector downloads it from the Hugging Face Hub.

| Env var | Default | Meaning |
|---|---|---|
| `DATA_VERSION` | `v1` | output folder name |
| `MAX_IMAGES` | `0` (all) | seeded subsample for quick runs |
| `SEED` | `215` | subsample seed |
| `FORCE` | `false` | redo even if the manifest is current |

Run alone: `docker compose run --rm data-collector`.
