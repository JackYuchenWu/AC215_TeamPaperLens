# model-training

Baseline model for the proposal's core step: **rank the dish names on a menu against a photo
of a dish**. At this milestone the baseline is zero-shot CLIP, adapted through prompt templates
and the candidate set rather than by updating weights (fine-tuning is the planned next step).

**Experiment grid** (`CLIP_MODELS` x `PROMPT_TEMPLATES` x candidate source):

| axis | values |
|---|---|
| model | `openai/clip-vit-base-patch32`, `openai/clip-vit-base-patch16` |
| prompt template | `plain` = `{}`; `food` = `a photo of {}, a type of food.`; `menu` = `a photo of the dish {} served at a restaurant.` |
| candidates | `oracle` (ground-truth menu names) vs `ocr` (names the processor extracted from the OCR'd menu) |

**Metrics** per run: menu top-1/top-3/top-5 accuracy and MRR (chance is 1/`DISHES_PER_MENU`),
number of samples whose true name the OCR/parser lost, dataset-wide text-to-image recall@1/5/10,
and seconds per image. Everything is written to `data/models/<MODEL_VERSION>/`:

```
experiment_log.json   all runs + config + data lineage (processed manifest SHA-256)
metrics.md            summary table
model_card.json       primary model + best template; the API reads this at startup
embeddings/*.npz      image embeddings per model
manifest.json         config hash + file hashes
```

The primary model's image embeddings are also upserted into ChromaDB (collection
`dish-images-<DATA_VERSION>-<model>`) so the API can answer "which dataset dishes look like this photo?".
Set `SKIP_CHROMA=true` to run without the vector DB.

Hyperparameters: no training loop yet, so the relevant knobs are the model checkpoint, the
prompt template, the CLIP logit scale (100, as in the CLIP paper) and the candidate set.

Run alone: `docker compose run --rm model-training`. CPU only by default (about 1 to 3 minutes for
720 images on a laptop); set `MAX_EVAL_SAMPLES` for a quick smoke test.
