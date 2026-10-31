# data-processor

Turns the raw snapshot into everything the trainer and the API need.

```
data/processed/<DATA_VERSION>/
├── images224/img_0000.jpg     224x224 RGB (EXIF-corrected, shortest-side resize + center crop)
├── menus/menu_000.png|.json   synthetic menu render + ground truth (dish -> image id)
├── ocr/menu_000.json          OCR lines: text, confidence, 4-point bbox
├── dishes/menu_000.json       extracted dish names per parser + recall/precision vs truth
├── eval_samples.jsonl         {image_id, image_path, menu_id, dish_name, caption}
└── manifest.json              config hash, upstream manifest SHA-256, OCR/extraction metrics, file hashes
```

**Why synthetic menus?** The dataset has dish photos with names but no menus. To exercise the
full proposal pipeline (OCR, extraction, ranking) reproducibly we render menus that list the
dishes with prices, section headers, descriptions and footer noise, varying font, case, dot
leaders, blur and rotation. The ground truth is exact, so OCR and extraction get real metrics.

**Stages**

1. Image preprocessing (`IMAGE_SIZE`, default 224).
2. Menus: images are shuffled (seeded) and grouped `DISHES_PER_MENU` at a time; names are unique within a menu.
3. OCR with `OCR_ENGINE=paddle` (PaddleOCR 3, the proposal's choice) or `tesseract`. If PaddleOCR cannot load, the processor logs a warning and falls back to Tesseract; `manifest.json` records `ocr_engine_used`.
4. Dish-name extraction with `MENU_PARSER=rules` (default). Set `RUN_LLM_PARSER_EXPERIMENT=true` to also run the Qwen2.5-0.5B-Instruct parser for comparison (about 1 GB download, cached in the `model_cache` volume). The manifest also reports the rule parser's recall on *perfect* OCR text, which separates OCR errors from parser errors.

Run alone: `docker compose run --rm data-processor`. Idempotent: skipped when `manifest.json` matches the config (`FORCE=true` to redo).
