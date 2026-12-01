# Dish Match

[![CI](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/ci.yml/badge.svg?branch=milestone4)](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/ci.yml)

Dish Match finds a dish on a menu. You upload a photo of a dish and one or more photos of a menu.
The app tells you which menu item the dish is, how confident it is, and which other items are
close.

Two models do the work. Qwen 3.5 reads the menu photos. SigLIP 2, which we fine tuned on dish
photos, matches the dish photo against the menu items.

You can try the deployed app at https://dishmatch-155769169649.us-central1.run.app. The models
sleep when nobody uses the app. After a quiet period they need about 12 minutes to start, and the
badge in the corner shows `warming` until they are ready.

## Documents

| Document | What it covers |
|---|---|
| [Application design](docs/ms4/app_design.md) | The interface, the architecture, the data flow and the code organization |
| [API.md](API.md) | Every endpoint with example requests and responses |
| [TESTING.md](TESTING.md) | The testing strategy, the tools and how to run the tests |
| [Milestone 3 report](docs/ms3/README.md) | Model training, the training pipeline, cloud deployment and monitoring |
| [STORAGE.md](STORAGE.md) | The layout of the cloud storage bucket |

## Components

| Component | Folder | What it does |
|---|---|---|
| Frontend | `src/frontend-app` | The web page. It is built with React and served by nginx. |
| API | `src/api-service` | The backend. It receives the photos, calls the two models and returns the answer. It is built with FastAPI. |
| Shared package | `src/dishmatch-core` | The data formats, the prompts and the decision rules that the other Python components share. |
| Model services | `src/model-server` | The menu reader and the scorer. Each one runs as its own service and needs a GPU. |
| Training | `src/finetune-data`, `src/model-finetune`, `src/ml-workflow` | The code that prepares the data, fine tunes the scorer and runs the training pipeline on Vertex AI. |
| Deployment | `src/deployment` | The scripts that deploy the app to Cloud Run and set up monitoring. |

## Run the app locally

You need Docker. Start the app from the top folder of the repository.

```bash
make up
```

This command builds and starts the frontend container and the API container. You can then open
these addresses.

| What | Address |
|---|---|
| The app | http://localhost:3000 |
| The API | http://localhost:8000 |
| The interactive API page | http://localhost:8000/docs |

Stop the app with this command.

```bash
make down
```

### Connect the models

The frontend and the API start without the models, but a match needs both model services. Both
need a GPU, so they do not run inside the two local containers. The API finds them through three
settings in the file `.env`, which `make up` creates from `.env.example` the first time.

| Setting | Meaning |
|---|---|
| `VLLM_URL` | The address of the menu reader |
| `SCORER_URL` | The address of the scorer |
| `MODEL_API_KEY` | The key that both model services expect |

If your Google account has access to our cloud project, you can connect the local app to the
deployed models. The default addresses in `.env` already match the steps below.

1. Install the tunnel tool once.

   ```bash
   gcloud components install cloud-run-proxy
   ```

2. Open a tunnel to the menu reader and leave it running in its own terminal.

   ```bash
   gcloud run services proxy dishmatch-reader --region us-east4 --port 8001 --project ac215-513523
   ```

3. Open a tunnel to the scorer and leave it running in another terminal.

   ```bash
   gcloud run services proxy dishmatch-scorer --region us-east4 --port 8003 --project ac215-513523
   ```

4. Print the model key and write it after `MODEL_API_KEY=` in the file `.env`.

   ```bash
   gcloud secrets versions access latest --secret model-api-key --project ac215-513523
   ```

5. Run `make up`. The models sleep when idle, so the badge shows `warming` for up to 12 minutes
   before it turns to `live`.

On a machine with an NVIDIA GPU you can instead run both model services yourself. The steps are in
the [model server guide](src/model-server/README.md).

When the models cannot be reached, the page still loads. The badge in the corner shows `lite`, and
a match shows an error sentence.

### See the interface without the models

The frontend has a mock mode that answers with a stored sample response. It needs Node.js and no
backend.

```bash
cd src/frontend-app
npm install
VITE_MOCK=1 npm run dev
```

Then open http://localhost:5173.

## Use the app

1. Open the app and wait until the badge in the corner shows `live`.
2. Add a photo of your dish. You can use `docs/samples/dish_photo.jpg`.
3. Add one to five photos of the menu. You can use `docs/samples/menu_photo.png`.
4. Press **Find my dish**. The button shows the current step while the app works.
5. Read the best match and its confidence. Open **See what we read** to check every item the app
   found on the menu.

You can also call the API directly.

```bash
curl -s -F dish_image=@docs/samples/dish_photo.jpg -F menu_images=@docs/samples/menu_photo.png http://localhost:8000/api/match
```

## Demo

This screenshot shows the frontend after a real match. It was taken on 1 December 2026 from the
local app at `http://localhost:3000`. The local API called the two models on Cloud Run.

![The app showing the best match for the sample dish photo](docs/ms4/img/screenshot_4_result.png)

The frontend sent the two sample photos to `POST /api/match`. The API answered with status 200
after 18.5 seconds. The reader found 10 items on the menu, which took 18.2 seconds, and the scorer
chose Ginger Chicken and Broccoli with high confidence.

The [application design](docs/ms4/app_design.md) shows a screenshot of every screen, including the
loading state and the error state.

## Tests and continuous integration

GitHub Actions runs five jobs on every push and every pull request.

| Job | What it checks |
|---|---|
| Lint | flake8 on the Python code. ESLint, Prettier and the TypeScript compiler on the frontend. |
| Backend tests | The unit, integration and system tests with pytest. The job fails when coverage is below 50 percent. |
| Frontend tests | The component tests, the API client tests and a full user journey with Vitest. |
| Build | Both Docker images are built and started. The job then checks that the app answers. |
| End to end tests | A real browser drives both containers, with fake models behind the API. |

The backend has 83 tests and 80 percent coverage. The frontend has 53 tests and 96 percent line
coverage. Four more tests run in a real browser. Each run shows the test counts and the coverage on its summary page.

You can run the same checks on your machine.

```bash
make lint
make test
make test-e2e
make coverage
```

[TESTING.md](TESTING.md) explains the strategy and every command.

## Model training and cloud deployment

We fine tuned the scorer with LoRA on two public sets of dish photos. The training runs on Vertex
AI, and a Vertex AI pipeline automates the steps from data preparation to model export. On the
CNFOOD 241 test set the fine tuned scorer picks the right item from a menu of ten 98 percent of
the time. The model scored 89 percent before fine tuning.

The deployed app runs on Cloud Run as three services. One public service holds the frontend and
the API. Two private services run the models on GPUs and shut down when they are idle.

The [Milestone 3 report](docs/ms3/README.md) has the details, the commands and the results.
