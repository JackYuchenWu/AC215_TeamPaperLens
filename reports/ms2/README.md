# Milestone 2 evidence

Everything here was produced by `docker compose --profile pipeline up --build` (`make all`) on a laptop (Windows 11, Docker
Desktop, CPU only) on 2026-10-31. Paths under `data/` are git-ignored; this folder keeps the
small artifacts that show the pipeline works end to end.

## Pipeline logs (`logs/`)

| File | Stage | What to look for |
|---|---|---|
| `data-collector.log` | ingestion | 720 images copied, archive SHA-256, manifest written |
| `data-processor.log` | preprocessing | 720 images resized, 72 synthetic menus, PaddleOCR 3.97 s/menu, rule parser recall 0.982 / precision 0.983 (1.0 on perfect OCR text) |
| `model-training.log` | baseline model | 12 experiment runs, best config, 720 embeddings indexed in ChromaDB |

## Sample input -> output (`sample/`)

1. `dish_photo.jpg` (img_0394, true dish "Ginger Chicken and Broccoli") and `menu_photo.png`
   (synthetic menu `menu_000`, ground truth in `menu_ground_truth.json`).
2. `menu_ocr.json`: 31 OCR lines with confidences and boxes; `menu_dishes.json`: the 10 dish names the rule parser extracted (recall 1.0 on this menu).
3. `api_match_response.json`: `POST /api/match` with the two images. The true dish is rank 1 with
   score 0.927; OCR 3.96 s, parsing 1 ms, CLIP ranking 0.30 s.
4. `api_similar_response.json`: `POST /api/similar` returns the same photo (similarity 1.0) then two broccoli dishes from the ChromaDB index.
5. `api_version_response.json`: data/model versions and manifest hashes reported by the running API.

Reproduce the request (port 8000 by default, `API_PORT` in `.env`):

```bash
curl -s -F dish_image=@reports/ms2/sample/dish_photo.jpg -F menu_image=@reports/ms2/sample/menu_photo.png -F top_k=5 http://localhost:8000/api/match
```

## Experiments

`metrics.md` is the table written by `model-training`; `experiment_log.json` has every run with
hyperparameters, timings and worked examples; `model_card.json` is what the API loads.

Headline numbers (720 photos, 10 dishes per menu, chance top-1 = 0.10):

| model | best template | top-1 (oracle names) | top-1 (OCR names) | top-3 (OCR) | s/img CPU |
|---|---|---|---|---|---|
| CLIP ViT-B/32 | menu | 0.700 | 0.686 | 0.889 | 0.014 |
| CLIP ViT-B/16 | food | 0.760 | 0.739 | 0.904 | 0.049 |

Observations and rationale for next decisions:

- **OCR + parsing is not the bottleneck.** Only 13 of 720 samples lose their true name between
  the menu image and the candidate list (OCR candidates cost about 1.5 points of top-1).
- **Prompt templates matter little (about 1 point)**; the model size matters more (+5 points for
  B/16 at 3.5x the compute). B/32 stays the API default for latency; B/16 is the first upgrade.
- **Text-to-image retrieval over all 720 photos is hard (R@1 about 0.10 to 0.16)**: many captions
  are near-duplicates ("beef with broccoli" vs "broccoli beef"), which is exactly why the app
  restricts candidates to the dishes on the user's menu.
- Next iteration: real menu photos (OCR on photos vs renders), a light CLIP adaptation
  (linear probe or fine-tune) on dish photos, and larger checkpoints.

## Data versioning

`*_manifest_excerpt.json` are the three stage manifests with the file-hash lists shortened.
Each downstream manifest carries `upstream_fingerprint` (config hash + file hashes of the upstream stage), so the model card -> processed
manifest -> raw manifest -> dataset archive SHA-256 chain is fully traceable.
