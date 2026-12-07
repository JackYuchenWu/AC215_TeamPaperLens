# Dish Match: Application Design

Dish Match helps a person find a dish on a menu. The user takes a photo of a dish and a photo of
the menu. The app answers with the menu item that the dish most likely is.

This document explains how the app looks, how it is built, and how the code is organized.

## 1. User interface

The app has one page. The left side holds the photos and the button. The right side shows the
answer. On a narrow screen the two sides stack, with the photos on top.

The project topic changed after Milestone 2, so the earlier mockups showed a different app. The
wireframes below were drawn for Dish Match. Under each wireframe is a screenshot of the running
app in the same state. We took the screenshots from the local app at `http://localhost:3000`
while its API called the two models on Cloud Run.

### Primary user flow

```mermaid
flowchart LR
    empty["Empty screen"] -->|adds a dish photo and menu photos| ready["Photos added"]
    ready -->|presses Find my dish| working["Working"]
    working -->|a match is found| result["Result"]
    working -->|the dish is not on the menu| unsure["Dish not on the menu"]
    working -->|something goes wrong| error["Error"]
    result -->|changes a photo| ready
    unsure -->|changes a photo| ready
    error -->|changes a photo or tries again| ready
```

### Screen 1. Empty screen

The user sees two places to add photos and an empty answer area that explains what to do. The
button is disabled until both kinds of photo are present. The badge in the corner shows whether
the models are ready.

![Wireframe of the empty screen](img/wireframe_1_empty.svg)

![Screenshot of the empty screen](img/screenshot_1_empty.png)

### Screen 2. Photos added

The user adds one dish photo and up to five menu photos. Each photo has a small button that
removes it. The main button is now active.

![Wireframe with photos added](img/wireframe_2_ready.svg)

![Screenshot with photos added](img/screenshot_2_ready.png)

### Screen 3. Working

After the user presses the button, the button text shows the current step. It reads "Checking
photos", then "Reading 2 menus", then "Matching". This is the loading indicator.

![Wireframe of the working state](img/wireframe_3_working.svg)

![Screenshot of the working state](img/screenshot_3_working.png)

### Screen 4. Result

The answer card shows the best match, its menu section and price, and a confidence bar with a
label. Two other possible items appear below. A second card lists every item the app read from
the menu, with the winner marked.

![Wireframe of the result](img/wireframe_4_result.svg)

![Screenshot of the result with the menu list open](img/screenshot_5_menu_read.png)

### Screen 5. Dish not on the menu

When the model is not confident that the dish is on the menu, the app says so and lists the
closest items. The interface supports this state. The backend rule that triggers it is switched
off until we have tuned it, so today the app always shows a best match. For that reason this
state has no screenshot.

![Wireframe for a dish that is not on the menu](img/wireframe_5_not_sure.svg)

### Screen 6. Error

When something goes wrong, one red sentence under the button explains the problem. Examples are a
photo that is not a menu, a model that is not available, and a lost connection. The user can
change a photo or press the button again.

![Wireframe of the error state](img/wireframe_6_error.svg)

![Screenshot of the error state](img/screenshot_6_error.png)

## 2. Solution architecture

The app has four running parts. Two of them serve the user and two of them run the models.

```mermaid
flowchart LR
    user(["User in a browser"])
    subgraph app ["Dish Match app"]
        web["Web container<br/>nginx and the React frontend"]
        api["API container<br/>FastAPI"]
    end
    subgraph models ["Model services on GPUs"]
        reader["Menu reader<br/>Qwen 3.5 on vLLM"]
        scorer["Scorer<br/>SigLIP 2 with LoRA"]
    end
    bucket[("Cloud Storage bucket<br/>model weights")]
    train["Training pipeline<br/>Vertex AI"]

    user -->|opens the page and uploads photos| web
    web -->|forwards API calls| api
    api -->|menu photos| reader
    api -->|dish photo and menu items| scorer
    bucket -->|weights| reader
    bucket -->|weights| scorer
    train -->|fine tuned scorer| bucket
```

* **Web container.** It serves the frontend and forwards every API call to the API container. The
  browser therefore talks to one address only.
* **API container.** It receives the photos, calls the two models in the right order, and builds
  the answer. It holds no model weights, so it starts fast and needs no GPU.
* **Menu reader.** This is a vision language model. It reads a menu photo and returns the items as
  structured data.
* **Scorer.** This is an image and text matching model that we fine tuned on dish photos. It
  checks that the photos are valid, and it scores the dish photo against every menu item.
* **Bucket and training pipeline.** The training pipeline writes the fine tuned scorer to the
  bucket. Both model services load their weights from the bucket when they start.

The web and API containers run on a laptop with Docker Compose. The two model services need a GPU,
so they run on Cloud Run. The deployed app runs all four parts on Cloud Run.

## 3. Technical architecture

| Part | Technologies |
|---|---|
| Frontend | React 19, TypeScript, Vite, plain CSS |
| Web container | nginx |
| API | Python 3.12, FastAPI, Uvicorn, Pydantic, httpx |
| Menu reader | Qwen 3.5 9B served by vLLM |
| Scorer | SigLIP 2 with a LoRA adapter, PyTorch, Transformers, FastAPI |
| Training | PyTorch, PEFT, Weights and Biases, Vertex AI custom jobs, Kubeflow Pipelines |
| Storage | Google Cloud Storage |
| Packaging and deployment | Docker, Docker Compose, Cloud Run |
| Testing and CI | pytest, Vitest, Testing Library, Playwright, flake8, ESLint, Prettier, GitHub Actions |

We used the following design patterns.

1. **The API holds no models.** Each model runs as its own service, and the API reaches it through
   a small client class. This keeps the API light and lets each part scale on its own.
2. **Model clients are passed in.** The function that creates the API accepts the model clients as
   an argument. The tests pass in fake clients, so every test runs without a GPU.
3. **One address for the browser.** nginx serves the page and forwards API calls. The frontend
   never needs to know where the API runs.
4. **Shared core package.** The data formats, the prompts and the decision rules live in one
   package named `dishmatch-core`. The API and the training code use the same package.
5. **One error format.** Every error has the same JSON format with a sentence for the user. Every
   response carries a request identifier that also appears in the logs.
6. **Menu cache.** The API remembers the menus it has read. A second request with the same menu
   photo skips the slow reading step.

## 4. Data flow

Data moves through the system in two separate flows. The training flow runs when we update the
model. The inference flow runs for every request.

```mermaid
flowchart TD
    subgraph training ["Training flow"]
        raw[("Raw dish photo datasets")] --> prep["Prepare data<br/>decode, remove duplicates, split"]
        prep --> sets[("Training, validation and test sets")]
        sets --> tune["Fine tune SigLIP 2 with LoRA"]
        tune --> pick["Select the best run and export it"]
        pick --> weights[("Scorer model in the bucket")]
    end
    subgraph inference ["Inference flow"]
        photos["Dish photo and menu photos"] --> resize["API validates and resizes the photos"]
        resize --> gate["Scorer checks that the photos show food and a menu"]
        gate --> read["Reader turns each menu photo into a list of items"]
        read --> match["Scorer ranks the items against the dish photo"]
        match --> answer["API builds the JSON response"]
        answer --> page["Frontend shows the best match"]
    end
    weights -.->|loaded when the scorer starts| gate
    weights -.-> match
```

**Training flow.** The training data comes from two public sets of dish photos, CNFOOD 241 and BD
Food33, stored in the bucket. The preparation step decodes the images, removes duplicates and splits them into
training, validation and test sets. A Vertex AI pipeline then fine tunes the scorer with several
LoRA settings, selects the best run on the validation set, and exports that model to the bucket.

**Inference flow.** The frontend sends the photos to the API. The API resizes them and asks the
scorer whether they show food and a menu. The reader then extracts the menu items, and the scorer
ranks those items against the dish photo. The API returns the ranking and the decision as JSON,
and the frontend displays them.

## 5. Sequence diagram

This diagram shows what happens when the user presses Find my dish.

```mermaid
sequenceDiagram
    actor User
    participant Frontend
    participant Web as Web container
    participant API
    participant Scorer
    participant Reader

    User->>Frontend: Adds photos and presses Find my dish
    Frontend->>Web: POST /api/match with the photos
    Web->>API: Forwards the request
    API->>API: Validates and resizes the photos
    API->>Scorer: Do the photos show food and a menu?
    Scorer-->>API: Yes
    API->>Reader: Read each menu photo
    Reader-->>API: List of menu items
    API->>Scorer: Score the dish photo against every item
    Scorer-->>API: A score for each item
    API->>API: Ranks the items and picks the winner
    API-->>Web: JSON response
    Web-->>Frontend: JSON response
    Frontend-->>User: Shows the best match and the confidence
```

If a step fails, the API stops and returns an error instead. For example, it returns status 422
when a photo fails the check. The frontend then shows the error sentence under the button.

## 6. API contract summary

| Method | Path | Request | Response |
|---|---|---|---|
| POST | `/api/match` | A form with `dish_image`, one to five `menu_images`, and the optional fields `top_k` and `explain` | The menus that were read, the ranked items, the decision with its confidence, and the time of each step |
| POST | `/api/match/text` | A form with `dish_image` and `dish_names` | The same format as `/api/match` |
| POST | `/api/menu/parse` | A form with one to five `menu_images` | The menus that were read |
| GET | `/health` | Nothing | The status of the app and of each model |
| GET | `/api/version` | Nothing | The API version, the models in use and the settings |

Every error has the same JSON format with the fields `error`, `detail` and `request_id`. The API
uses status 400 for wrong input, 422 for a photo that fails the check, 503 for a model that is
not available, and 504 for a model that takes too long.

The full specification with example responses is in [API.md](../../API.md). The running API also
serves an interactive page at `/docs`.

## 7. Code organization

All code lives under `src`. Each folder is one component with its own dependencies and README. The folders fall into four groups.

| Group | Folder | What it holds |
|---|---|---|
| Frontend | `src/frontend-app` | The React app. The `components` folder holds the interface parts, `api.ts` holds the API client, `__tests__` holds the component tests, and `e2e` holds the browser tests. The nginx settings are here too. |
| Backend | `src/api-service` | The FastAPI app. The file `main.py` defines the endpoints, `pipeline.py` runs the steps of a match, and `clients` holds one client for each model. The tests are split into unit, integration and system folders. |
| Backend | `src/dishmatch-core` | The shared package with the data formats, the prompts and the decision rules. |
| Backend | `src/model-server` | The two model services, which are the scorer server and the settings for the menu reader. |
| Data science | `src/finetune-data` | The code that builds the training, validation and test sets. |
| Data science | `src/model-finetune` | The LoRA training, the evaluation and the model export. |
| Data science | `src/ml-workflow` | The Vertex AI pipeline that runs the steps above in order. |
| Data science | `src/data-collector`, `src/data-processor`, `src/model-training` | The baseline pipeline from Milestone 2. |
| Operations | `src/deployment` | The Cloud Run deployment scripts and the monitoring settings. |
| Operations | `.github/workflows` | The CI pipeline. |

The top level of the repository holds the files that tie the components together. These are
`docker-compose.yml` for the local app, the `Makefile` with the common commands, and the documents
[README.md](../../README.md), [API.md](../../API.md), [TESTING.md](../../TESTING.md) and
[STORAGE.md](../../STORAGE.md).
