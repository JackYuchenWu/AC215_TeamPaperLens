# Testing the Docker pipeline

There are four tests:

| Test | What it proves | Time |
|---|---|---|
| **A. Warm run** in the main repo | Images build, containers start, mounts and versioning work, skip logic works, results match local runs | ~10 min (mostly the first image build) |
| **B. Cold run** in a clean copy | The whole pipeline works from nothing: OpenAlex → corpus → indexes → evaluation. This is what a TF or new teammate experiences. | B1 (1,000 papers): ~10 min. B2 (full 20k papers): ~16 min measured, ~14 of them SPECTER2 on CPU |

| **C. API** in Docker | The `api` container serves the contract on the same indexes (hybrid ranking) | ~5 min |
| **D. Frontend** in Docker | `docker compose up` brings up the whole app: UI → API → retrieval | ~2 min |

Run A first. Only run B after A passes.

**Status:**

| Test | Last run | Result |
|---|---|---|
| A | 2026-10-09 | passed |
| B | 2026-10-09 | passed: 847 s for the SPECTER2 index on CPU |
| C | 2026-10-16 | passed: api healthy 137 s after `up --build`; smoke `PASS` with `method=hybrid` |
| D | 2026-10-16 | passed: frontend served on :3000; search, details and evaluation work against the api container |

Evidence: [`docs/screenshots/`](screenshots/); logs in `logs/`.

---

## 0. Prerequisites (Windows 11)

1. **WSL2.** In an *administrator* PowerShell, run `wsl --install`, then reboot. Skip this if `wsl --status` already works.
2. **Docker Desktop.** Install it from https://www.docker.com/products/docker-desktop/ or with
   `winget install -e --id Docker.DockerDesktop`. Start it and wait until it shows *Engine running*.
   Settings → General → "Use the WSL 2 based engine" must be on.
3. **Resources.**
   - **Memory:** with the WSL2 backend, memory is set in `%UserProfile%\.wslconfig`. Give WSL at least 8 GB,
     then run `wsl --shutdown` and restart Docker Desktop:
     ```
     [wsl2]
     memory=12GB
     ```
   - **Disk:** images are stored on C: by default, so keep at least 15 GB free there. You can move them under
     Settings → Resources → Advanced → Disk image location.
4. **Verify the install:**
   ```bash
   docker version
   docker compose version
   docker run --rm hello-world
   ```
   `docker version` must show both a *Client* and a *Server* section.

---

## Test A: warm run (main repo, reuses existing data and indexes)

Run every command from the repo root (`ac215-project/`).

**A1. Validate the compose file.** This prints the resolved config; any YAML or schema error appears here.
```bash
docker compose config
```

**A2. Build both images.** The first build takes about 3–8 min, mostly downloading CPU torch.
```bash
docker compose build
```
```bash
docker images "paperlens/*"
```
Expected (measured in Test A on 2026-10-09):

| Image | Disk usage | Content size |
|---|---|---|
| `paperlens/data-pipeline:0.1.0` | 1.03 GB | 245 MB |
| `paperlens/retrieval:0.1.0` | 3.7 GB | 794 MB |

First build took 85 s.

**A3. Smoke-test each image without running the pipeline.**
```bash
docker run --rm paperlens/data-pipeline:0.1.0 --help
```
```bash
docker run --rm paperlens/retrieval:0.1.0 --help
```
```bash
docker run --rm --entrypoint python paperlens/retrieval:0.1.0 -c "import torch, faiss, bm25s, adapters; print(torch.__version__, torch.cuda.is_available(), faiss.__version__)"
```
Expected last line: `2.14.1+cpu False 1.15.1`. This confirms the image uses the CPU-only build of torch.

**A4. The one-command pipeline.**
```bash
docker compose up --build
```
Expected log lines (data and indexes already exist, so nothing is recomputed):
```
data-pipeline-1  | ... raw pull for openalex_nlp_v1 already complete (20000 works) -- skipping download
data-pipeline-1  | ... processed openalex_nlp_v1 matches its manifest (sha256 verified) -- skipping preprocess
data-pipeline-1 exited with code 0
indexer-1        | ... bm25 index at /artifacts/bm25_v1 is up to date with openalex_nlp_v1 -- skipping
indexer-1        | ... specter2 index at /artifacts/specter2_index_v1 is up to date with openalex_nlp_v1 -- skipping
indexer-1 exited with code 0
```
Then confirm both containers show `Exited (0)`:
```bash
docker compose ps -a
```

**A5. Evaluation in the container (CPU).** Takes about 1–2 min.
```bash
docker compose run --rm evaluate
```
- **Expected:** the quality metrics match the local GPU run *exactly*:
  ```
  bm25     recall@5=0.054 ... ndcg@10=0.138 ... map@100=0.061
  specter2 recall@5=0.060 ... ndcg@10=0.142 ... map@100=0.070
  ```
  This holds because the evaluation uses the same stored index and the same fixed query set. If the numbers
  differ, report it.
- **Latency** will show `latency (cpu_docker)` and is written to `latency_cpu_docker.json`. Test A measured
  79 ms p50 / 224 ms p95 for SPECTER2 title + abstract queries.
- **File changes:** the run rewrites files in `experiments/baseline_v1/`. `git diff` should show only the
  timestamp, device and latency changing.

**A6. Ad-hoc search through the container.** This proves query-time SPECTER2 encoding works inside Docker.
```bash
docker compose run --rm --no-deps indexer search "retrieval augmented generation for scientific literature" -k 5
```
The top 5 for each method should match `experiments/baseline_v1/sample_queries.md`.

**A7. Collect evidence for MS2.**
- Screenshots of `docker compose ps -a`, `docker images "paperlens/*"`, and the Docker Desktop *Containers* tab.
- The new log files in `logs/` (`data_pipeline_all_*.log`, `retrieval_build_*.log`, `retrieval_evaluate_*.log`).

---

## Test B: cold run (clean copy, nothing precomputed)

Test B must not touch the main repo's `data/`, `artifacts/` or `models/`, so it runs in a **separate folder**.

**B0. Make a clean copy of the code only.** Option 1 (if the code is pushed): clone the branch into a new folder.
Option 2 (local copy, PowerShell):
```bash
robocopy "E:\APCOMP 215 Project\ac215-project" "E:\paperlens-docker-test" /E /XD .git .venv data artifacts models logs baseline_v1 __pycache__
```
Then `cd E:\paperlens-docker-test`.
- **What the copy contains:** no data, indexes, models, logs or results. It **keeps
  `experiments/eval_sets/`**, the committed benchmark queries, exactly as a `git clone` would.
- **Why that matters:** don't exclude `eval_sets`. Re-sampling queries on a re-pulled snapshot picks mostly
  different queries, which makes the results incomparable (see "Test B results" below).

> **OpenAlex key (required for a cold run).** Since October 2026, OpenAlex refuses cursor paging past the first
> page without an API key (HTTP 401), so Test B needs a free key from https://openalex.org/settings/api.
> Copy `.env.example` to `.env` next to `docker-compose.yml` and set `OPENALEX_API_KEY=...`. `.env` is
> git-ignored, so never commit it. A full pull uses $0.02 of the key's free daily budget.

**B1. Fast cold test with 1,000 papers.**
```bash
docker compose build
```
```bash
docker compose run --rm data-pipeline all --version openalex_nlp_dev --max-papers 1000
```
```bash
docker compose run --rm --no-deps -e PAPERLENS_DATASET_VERSION=openalex_nlp_dev indexer build
```
```bash
docker compose run --rm --no-deps -e PAPERLENS_DATASET_VERSION=openalex_nlp_dev evaluate
```
Expected:
- `ingest done: 1000 works`
- `built bm25_v1: ~950 docs`
- `downloading allenai/specter2_base@3447645e ...`, i.e. the model is fetched at the *pinned* commit
- `built specter2_index_v1: ... on cpu`
- an evaluation report in `experiments/baseline_v1/report.md`
- a dev query set `experiments/eval_sets/citation_pred_v1__openalex_nlp_dev.json`. It is separate from the
  committed v1 file, which stays untouched.

The metrics will differ from the 20k run because the corpus is smaller and the queries are different.
That is expected.

**B2. Full cold run, exactly what the README promises.** First clear the B1 outputs. Keep `experiments/eval_sets`:
```bash
Remove-Item -Recurse -Force data, artifacts, experiments\baseline_v1, logs
```
```bash
docker compose up --build
```
```bash
docker compose run --rm evaluate
```
Expected lines and timings (measured in Test B on 2026-10-09; total about 16 min after the image build):
```
ingest ... filter matches 141251 works; pulling 20000 -> ~200 requests (~$0.0200)
page 200/200: 20000 works so far (94.3s, $0.0200 spent)
ingest done: 20000 works, 29.2 MB gzip on disk
preprocess: 20000 raw -> 19082 papers (12.2% missing abstract); 734519 edges, 206377 in-corpus
built bm25_v1: 19082 docs, vocab 33749, 1.1s
encoded 3200/19082 ...                     (progress every 3,200 papers)
built specter2_index_v1: 19082 x 768 on cpu in 857.4s (22 docs/s)
```

**Comparing with the main repo:**
- Open `data/metadata/openalex_nlp_v1.json` in both folders and compare `files.papers.sha256`. Expect it to
  **differ** slightly, even for a pull on the same day.
  - **What we saw in Test B:** 3 of 19,082 papers were swapped. They are among the 907 papers tied at 14
    citations exactly at the 20,000th-paper cutoff, and OpenAlex orders ties non-deterministically.
  - **Over longer gaps:** citation counts change as well.
  - **What should match:** row counts and metrics should be very close.
  - **To get the exact v1 dataset:** copy the data files; don't re-pull.
- Compare `hf_revisions` in `artifacts/specter2_index_v1/manifest.json`. They must be identical
  (`3447645e…`, `20815596…`, `3f444881…`).

**B3. Re-run to confirm the second run is fast.**
```bash
docker compose up
```
Everything should log `skipping` and finish in seconds.

### Test B results (2026-10-09)
| Check | Result |
|---|---|
| Cold pipeline in Docker | Passed. About 16 min: 94 s download, 4 s preprocessing, 1 s BM25, 857 s SPECTER2 on CPU. |
| Re-run (B3) | Passed; everything skipped in about 2 s |
| Model commits | Identical to the main repo |
| Dataset | 3 of 19,082 papers differ (ties at the cutoff, see above) |
| Metrics, **re-sampled** queries (the copy had no `eval_sets/`) | BM25 NDCG@10 0.119, SPECTER2 0.133. Lower, because only 71 of 500 queries overlapped with v1. |
| Metrics, test-copy data and CPU-built indexes scored on the **committed v1 queries** | BM25 0.054 / 0.082 / 0.238 / 0.138 / 0.061 / 0.313, SPECTER2 0.060 / 0.086 / 0.285 / 0.142 / 0.070 / 0.332 (Recall@5 / Recall@10 / Recall@100 / NDCG@10 / MAP@100 / MRR@10). **Identical to the main repo** to 3 decimals. |

**Conclusion:** the pipeline reproduces the results end to end. The data was re-pulled, the indexes were built on
CPU instead of GPU, and it ran in Docker instead of on Windows, yet the numbers match. The only thing that must be
held fixed is the committed query file.

**What changed after Test B:**
- **Eval set filename:** the eval set file now includes the dataset version, so dev runs can't overwrite it.
- **Reusing a committed eval set on a slightly different snapshot:** ids missing from that snapshot are now
  dropped with a warning instead of crashing the run.

---

## Test C: the API in Docker (main repo)

This verifies that the `api` container serves the contract in `docs/api_contract.md` on top of the same indexes.
**Passed on 2026-10-16** (output in [`screenshots/docker_running_instances.txt`](screenshots/docker_running_instances.txt)).

**C1. Build the API image.** The build context is `services/`, because the API depends on `../retrieval`.
```bash
docker compose build api
```
```bash
docker images "paperlens/*"
```
Record the size of `paperlens/api:0.1.0`. It should be close to the retrieval image (CPU torch).

**C2. Start the pipeline and the API.** This runs in the foreground; use `-d` to detach.
```bash
docker compose up --build
```
Expected, after `data-pipeline` and `indexer` log "skipping" and exit 0:
```
api-1  | ... starting paperlens-api 0.1.0 (ranking=hybrid, device=cpu)
api-1  | ... ready: openalex_nlp_v1, 19082 papers, SPECTER2 on cpu
```
`docker compose ps` should show the api as `healthy` once it has loaded.

**C3. End-to-end check, from a second terminal:**
```bash
docker compose exec api python -m paperlens_api.smoke
```
Every line should start with `ok`, ending in `PASS`. The same check passed against a local server on
2026-10-14: DOI search 46 ms, text search 28–71 ms, and a real 637 KB arXiv PDF download.

**C4. Look at it in a browser.** Open http://localhost:8000/docs, then try `POST /api/v1/searches` with
`{"query": "10.48550/arxiv.2312.07559"}`.

**C5. Evidence for MS2:** a screenshot of `docker compose ps` with the api `healthy`, the smoke output, and
`logs/api_*.log`. Saved in `docs/screenshots/docker_running_instances.{png,txt}`.

---

## Test D: the frontend in Docker (main repo)

The `frontend` image is a Vite build served by nginx. Its build context is the **repo root**, because the
About and Evaluation pages read committed results at build time. The root `.dockerignore` sends only
`services/frontend`, `data/metadata`, the index manifests and the experiment results.

**D1. Build and start everything:**
```bash
docker compose up --build -d
```
```bash
docker compose ps -a
```
Expected:
- `data-pipeline` and `indexer` show `Exited (0)`;
- `api` shows `running (healthy)`;
- `frontend` shows `running` on `0.0.0.0:3000->80`.

The frontend waits for the api to be healthy.

**D2. Check it in a browser.** Open http://localhost:3000:
- search `hallucination in large language models`;
- the cards show both *Semantic similarity* and *Keyword score* (hybrid);
- open *Details*, then open the *Evaluation* page;
- reload on `/evaluation` to check that deep links work (nginx falls back to `index.html`).

**D3. API on another host.** The browser calls the API directly, so the API address is baked in at build time:
```bash
PAPERLENS_API_BASE=http://my-vm:8000 docker compose build frontend
```

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `error during connect` / `Cannot connect to the Docker daemon` | Docker Desktop is not running. Start it and wait for *Engine running*. |
| Build fails at `COPY --from=ghcr.io/astral-sh/uv` | Network or proxy problem pulling from GitHub's registry. Retry, or check VPN/proxy. |
| `uv sync --frozen` fails with "lockfile needs to be updated" | Someone edited `pyproject.toml` without re-locking. Run `uv lock` in that service folder and commit `uv.lock`. |
| `indexer` exits with `FileNotFoundError ... papers.parquet` | The data pipeline failed. Check `docker compose logs data-pipeline`. |
| `was pulled with a different config. Bump the dataset version or use --force` | `DatasetConfig` changed but `--version` did not. Use a new version id, or add `--force` to re-download. |
| `OpenAlex refused the request (401): an API key is required for cursor paging` | Set `OPENALEX_API_KEY` in `.env` (see `.env.example`), then re-run; the pull resumes from the last saved page. |
| `OpenAlex daily budget exhausted` | Add `OPENALEX_API_KEY` to `.env`, or wait for the reset shown in the message. A re-run resumes from the last saved page. |
| `indexer` exits with code **137** | Out of memory while encoding. Raise WSL memory in `.wslconfig` (see step 0). |
| `RuntimeError: ... built from a different dataset; rebuild the index` | The data changed after the indexes were built. Run `docker compose up indexer`, which rebuilds automatically. |
| `evaluate` tries to download models although `models/` exists | The `models/` folder in this directory doesn't contain the pinned commits. It will download them (~430 MB); this is normal in a cold run. |
| Very slow file access | Windows → Linux bind mounts are slow, but our files are small. For speed, put the repo inside the WSL filesystem (`\\wsl$\Ubuntu\home\...`). |
| Linux/macOS hosts: output files are owned by `root` | `sudo chown -R $USER data artifacts models logs experiments` |
| `api` stays `starting` / `/health` returns 503 | Models are still loading; wait for the `ready:` log line. If a check shows `failed`, the log above it has the cause (usually missing `data/` or `artifacts/`). |
| `port is already allocated` for 8000 | Another server is running on 8000. Stop it, or change the mapping to `"8080:8000"`. |
| Browser shows a CORS error | Set `PAPERLENS_CORS_ORIGINS=http://localhost:<frontend port>` in `.env` (the default `*` allows all origins). |

## Cleanup
```bash
docker compose down
```
```bash
docker image rm paperlens/data-pipeline:0.1.0 paperlens/retrieval:0.1.0
```
```bash
docker builder prune
```
