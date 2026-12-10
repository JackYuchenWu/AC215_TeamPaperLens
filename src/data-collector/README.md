# data-collector

Downloads the Chinese Food Caption dataset (720 photos) into a versioned raw snapshot in
`data/raw/<version>/`.

Run: `docker compose run --rm data-collector`
Test: `cd src/data-collector && uv run pytest --cov`
