# ML workflow

A Vertex AI pipeline fine-tunes the scorer:

```
prepare-data ─► baseline (zero-shot) ─► LoRA training per rank ─► select-best ─► export-scorer
```

| Step | What it does |
|---|---|
| `prepare-data` | Preprocesses the raw data from `gs://…/raw/vN` into train, validation and test splits |
| baseline | Evaluates zero-shot SigLIP 2 |
| LoRA training | Trains and evaluates one model per rank |
| `select-best` | Picks the rank with the best validation score |
| `export-scorer` | Publishes the model only if it passes the thresholds below |

## Automation

[`ml-pipeline.yml`](../../.github/workflows/ml-pipeline.yml):

| Trigger | Action |
|---|---|
| Change to the training code on `main` | Builds the images and runs the pipeline |
| New data (checked daily): a complete `raw/vN/` newer than the last run | Runs the pipeline on it |
| A newly published model (checked daily) | Deploys it to the scorer service |

## Thresholds

Set in [`thresholds.json`](thresholds.json) and measured on the test split.

| Rule | Metric | Threshold |
|---|---|---|
| Absolute floor | menu top-1 on CNFOOD-241 and BD-Food33 | ≥ 0.95 |
| Beat zero-shot | the same metrics against zero-shot SigLIP 2 | ≥ zero-shot |
| No regression on our photos | menu top-1 on the 720 caption photos | drop ≤ 0.02 |
| Not worse than production | CNFOOD + BD menu top-1 against the deployed model | ≥ deployed |

## Run

```bash
bash src/ml-workflow/run.sh --smoke   # small test run
bash src/ml-workflow/run.sh           # full run (~8 h)
```
