# model-finetune

Fine-tunes SigLIP 2 with LoRA, evaluates it, and exports the scorer model. The Vertex AI pipeline in
`src/ml-workflow` runs these steps.

Test: `make finetune-test`
