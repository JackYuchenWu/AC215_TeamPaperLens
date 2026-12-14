# Dish Match

[![CI](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/ci.yml)
[![CD](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/cd.yml/badge.svg?branch=main)](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/cd.yml)
[![ML pipeline](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/ml-pipeline.yml/badge.svg?branch=main)](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/ml-pipeline.yml)

Dish Match finds a dish on a menu. You upload a photo of a dish and photos of the menu. The app
returns the matching menu item and a confidence. Qwen 3.5 reads the menu, and a fine-tuned SigLIP 2
matches the photo to the menu items.

Public URL: http://34.149.93.122

Medium Post: https://medium.com/@wuyuchenjack/dish-matcher-find-the-dish-name-from-the-picture-7e8ecf938eed

DEMO Video: https://youtu.be/2TBeCRg7mfo

## Repository structure

| Folder | Contents |
|---|---|
| `src/frontend-app` | React frontend, served by nginx |
| `src/api-service` | FastAPI backend |
| `src/dishmatch-core` | Shared Python code: data formats, prompts, decision rules |
| `src/model-server` | GPU model services: menu reader and scorer |
| `src/data-collector`, `src/data-processor`, `src/model-training` | Baseline data and model pipeline |
| `src/finetune-data`, `src/model-finetune` | Fine-tuning data and LoRA training |
| `src/ml-workflow` | Vertex AI pipeline and retraining automation |
| `src/deployment` | Kubernetes (`k8s/`) and Cloud Run (`cloudrun/`) deployment |
| `.github/workflows` | CI, CD and the ML pipeline |

## Prerequisites and setup

- Docker with Compose, and `make` (Git Bash on Windows)
- [uv](https://docs.astral.sh/uv/) and Node.js 22, for the tests
- `gcloud` with `gke-gcloud-auth-plugin`, and `kubectl`, for deployment and the cloud models

Run the app locally:

```bash
make up      # app at http://localhost:3000, API at http://localhost:8000
make down
```

A match needs the two GPU model services. To use the deployed ones, open two tunnels and set
`MODEL_API_KEY` in `.env`:

```bash
gcloud run services proxy dishmatch-reader --region us-east4 --port 8001 --project ac215-513523
gcloud run services proxy dishmatch-scorer --region us-east4 --port 8003 --project ac215-513523
gcloud secrets versions access latest --secret model-api-key --project ac215-513523
```

Run the tests:

```bash
make lint
make test            # API and frontend
make test-services   # other Python containers
make test-http       # integration tests against the running API
make coverage
```

## Deployment

The web and API containers run on GKE Autopilot. The two GPU model services run on Cloud Run.

```bash
bash src/deployment/k8s/setup_gke.sh   # once: cluster, static IP, permissions
bash src/deployment/k8s/deploy.sh      # build, push and roll out
make cloudrun-scorer                   # GPU scorer on Cloud Run
make cloudrun-reader                   # GPU menu reader on Cloud Run
```

GitHub Actions automates this:

- **CI** runs on every push and pull request: lint, unit tests in every container, integration
  tests against the API, and a 70% coverage gate. See [TESTING.md](TESTING.md).
- **CD** deploys to GKE after CI passes on `main`.
- **ML pipeline** retrains on new data or code changes and deploys the new model only if it passes
  the thresholds. See [src/ml-workflow/README.md](src/ml-workflow/README.md).

Scaling commands and logs: [src/deployment/k8s/README.md](src/deployment/k8s/README.md) and
[docs/ms5/scaling](docs/ms5/scaling/README.md).

Pause the app to save cost, and resume it:

```bash
kubectl scale deployment --all -n dishmatch --replicas=0
kubectl delete ingress dishmatch -n dishmatch
gh workflow run cd.yml       # resume
```

## Usage

1. Open the app.
2. Add a dish photo, for example `docs/samples/dish_photo.jpg`.
3. Add one to five menu photos, for example `docs/samples/menu_photo.png`.
4. Press **Find my dish**.

Or call the API:

```bash
curl -F dish_image=@docs/samples/dish_photo.jpg -F menu_images=@docs/samples/menu_photo.png \
  http://localhost:8000/api/match
```

The API documentation is at `/docs` on the API.

![The app showing the best match for the sample photos](docs/img/screenshot_result.png)

## Known issues and limitations

- **Cold starts.** The GPU models scale to zero. The first match after a quiet period can take
  12–20 minutes and may time out. Retry when the badge shows `live`.
- **Cross-region calls.** The models run in us-east4 (GPU quota) and the app in us-central1, which
  adds latency.
- **HTTP only.** The public URL is a bare IP without TLS.
- **Hard photos.** Handwritten menus, dark photos and dishes not on the menu give low-confidence
  answers.
- **Retraining cost.** A full retrain takes about 8 hours on one GPU. Automatic runs are smoke runs,
  which take about 4 hours and never replace the production model.
- **Models outside Kubernetes.** A GKE GPU node pool cannot scale to zero, so the models stay on
  Cloud Run.
- **Paused deployment.** The GKE app may be paused to save cost. Resume it with CD as shown above.
