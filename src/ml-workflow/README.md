# ML Workflow

Orchestrates the end-to-end pipeline (collect → process → evaluate → deploy).

**In Milestone 2**, orchestration is `docker compose up`:
- `data-collector` runs first, then `data-processor` (`service_completed_successfully`), then `api-service`
  and `frontend-app`;
- every step is idempotent and versioned by its manifests.

**Planned (MS4):** the same steps as a Vertex AI Pipeline running the monthly incremental refresh. Each refresh
writes a new dataset version (`openalex_nlp_YYYY_MM`), rebuilds the indexes, reloads ChromaDB, runs the
`model-training` benchmarks, and promotes the new version only if long-tail NDCG@10 does not drop (see
[docs/ms1_feedback_response.md](../../docs/ms1_feedback_response.md)).

Follow the standard service layout described in the [root README](../../README.md#service-layout).
