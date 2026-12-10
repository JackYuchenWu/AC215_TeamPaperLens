# model-training

Baseline model: zero-shot CLIP that ranks the dish names on a menu against a dish photo. Writes
metrics and a model card to `data/models/<version>/`.

Run: `docker compose run --rm model-training`
Test: `cd src/model-training && uv run pytest --cov`
