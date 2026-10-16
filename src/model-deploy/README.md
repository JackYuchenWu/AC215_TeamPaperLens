# Model Deploy

Serves models for online and batch inference.

**In PaperLens today**, serving happens inside [`api-service`](../api-service/README.md):
- the SPECTER2 query encoder runs in-process on CPU;
- document vectors are served by ChromaDB.

A separate model server becomes worthwhile in MS3/MS4 if we switch to Qwen3-Embedding-0.6B (see
`experiments/content_v1`), where encoding on CPU may be too slow and a GPU inference endpoint (e.g. Vertex AI)
would hold the encoder.

Follow the standard service layout described in the [root README](../../README.md#service-layout).
