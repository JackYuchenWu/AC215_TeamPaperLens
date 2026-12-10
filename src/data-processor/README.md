# data-processor

Preprocesses the raw snapshot: resizes the images, renders synthetic menus, runs OCR and extracts
dish names into `data/processed/<version>/`.

Run: `docker compose run --rm data-processor`
Test: `cd src/data-processor && uv run pytest --cov`
