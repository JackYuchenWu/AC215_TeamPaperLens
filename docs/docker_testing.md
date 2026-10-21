# Docker setup and testing

Services in `docker-compose.yml`: `chromadb` (:8001), `data-collector` and `data-processor` (one-shot jobs),
`api-service` (:8000), `frontend-app` (:3000), and `model-training` (profile `eval`, run on demand).
Run all commands from the repo root.

| Test | Last run | Result |
|---|---|---|
| Warm run | 2026-10-09 | passed; all steps skipped, eval metrics identical to the local GPU run |
| Cold run, full pull | 2026-10-09 | passed; ~16 min total, 857 s of it SPECTER2 on CPU |
| API smoke test | 2026-10-16 | passed; api healthy 137 s after `up --build`, smoke `PASS` with `method=hybrid` |
| Frontend | 2026-10-16 | passed; search, details and evaluation pages work against `api-service` |

Evidence is in [`screenshots/`](screenshots/) (see
[`docker_running_instances.txt`](screenshots/docker_running_instances.txt)) and logs in `logs/`.

## 0. Setup (Windows 11)

1. WSL2: in an administrator PowerShell run `wsl --install` and reboot (skip if `wsl --status` works).
2. Docker Desktop: install from https://www.docker.com/products/docker-desktop/ or
   `winget install -e --id Docker.DockerDesktop`. Turn on Settings > General > "Use the WSL 2 based engine"
   and wait for *Engine running*.
3. Memory: with WSL2, Docker's memory limit comes from `%UserProfile%\.wslconfig`. Give it at least 8 GB, then
   run `wsl --shutdown` and restart Docker Desktop.
   ```
   [wsl2]
   memory=12GB
   ```
4. Disk: images go on C: by default; keep 15 GB free or move them under Settings > Resources > Advanced.
5. Check: `docker version` (must show Client and Server), `docker compose version`, `docker run --rm hello-world`.

Put `OPENALEX_API_KEY=...` in a file named exactly `.env` next to `docker-compose.yml` (copy `.env.example`).
OpenAlex rejects cursor paging without a key. `.env` is git-ignored.

## 1. Warm run (existing data and indexes)

```bash
docker compose up --build -d
docker compose ps -a
```
`data-collector` and `data-processor` should be `Exited (0)` with logs saying `skipping`; `chromadb` and
`api-service` `healthy`; `frontend-app` running on 3000. `up -d` returns before the one-shot jobs finish, so
check `docker compose logs -f data-processor` if the api is not up yet.

Evaluation (CPU, 1-2 min), which should reproduce `experiments/baseline_v1/`. Only the timestamp, device and
latency should change in `git diff`:
```bash
docker compose run --rm model-training evaluate      # also: latency, bias, benchmark
docker compose run --rm data-processor search "retrieval augmented generation for scientific literature" -k 5
```

## 2. Cold run (nothing precomputed)

Containers have fixed names, so first remove the main repo's stack, then clone into a separate folder and copy `.env`:
```bash
docker compose --profile eval down -v --rmi all --remove-orphans
git clone -b milestone2 https://github.com/JackYuchenWu/AC215_TeamPaperLens.git paperlens-test && cd paperlens-test   # then copy .env here
docker compose up --build -d
```
The pull is ~20k works (~2 min). SPECTER2 encoding of ~19.5k papers on CPU takes 15-60+ min depending on the
machine (`encoded N/...` is logged every 3,200 papers). See [local setup](retrieval_core.md) for GPU indexing.
A second `docker compose up` should skip everything in seconds.

Keep the committed `experiments/eval_sets/`. On 2026-10-09 a re-pull differed in 3 of 19,082 papers (citation
ties at the cutoff), and scored on the committed queries the metrics matched the main repo to 3 decimals.
Re-sampled queries gave different, incomparable numbers.

## 3. API smoke test

```bash
docker compose exec api-service python -m paperlens_api.smoke
```
Every line should start with `ok` and the last should be `PASS`. Interactive docs: http://localhost:8000/docs
(try `POST /api/v1/searches` with `{"query": "10.48550/arxiv.2312.07559"}`).

## 4. Frontend

Open http://localhost:3000, search `hallucination in large language models`, open a paper's details and the
Evaluation page, and reload on `/evaluation` to check deep links. The API address is baked in at build time:
```bash
PAPERLENS_API_BASE=http://my-vm:8000 docker compose build frontend-app
```

## Evidence to capture

New logs and Docker Desktop exports are git-ignored. Existing milestone evidence remains committed.

`docker compose ps -a`, smoke-test output, `docker images "paperlens/*"`, and screenshots of the UI, saved in
`docs/screenshots/`, plus the new `logs/*.log` files.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot connect to the Docker daemon` | Start Docker Desktop and wait for *Engine running*. |
| Pull of `chromadb/chroma` times out | `docker pull chromadb/chroma:1.5.9`, then retry. |
| OpenAlex 401 or daily budget exhausted | Check `.env` has `OPENALEX_API_KEY`; re-running resumes from the last saved page. |
| `was pulled with a different config` | Use a new `--version` or add `--force`. |
| `data-processor` exits with 137 | Out of memory; raise `memory` in `.wslconfig`. |
| `uv sync --frozen` says the lockfile needs updating | Run `uv lock` in that service folder and commit `uv.lock`. |
| `api-service` stays `starting` / `/health` returns 503 | Models still loading; wait for the `ready:` log line. |
| `port is already allocated` | Set `API_PORT`, `FRONTEND_PORT` or `CHROMA_PORT` in `.env`. |
| CORS error in browser | Set `PAPERLENS_CORS_ORIGINS=http://localhost:<port>` in `.env`. |
| Output files owned by root (Linux/macOS) | `sudo chown -R $USER data artifacts models logs experiments` |

Cleanup: `docker compose --profile eval down -v --rmi all --remove-orphans`, then `docker builder prune`.
