# Deployment

Infrastructure as code for GCP (Pulumi): cluster, storage buckets, service accounts, and IAM.

**Status: not part of Milestone 2** (local Docker Compose only). Planned for the deployment milestone:
- **Storage:** GCS buckets for `data/`, `artifacts/` and `models/`, replacing the host folders.
- **Vector database:** a persistent disk for ChromaDB.
- **Services:** `api-service` and `frontend-app` on GKE or Cloud Run.
- **Credentials:** a service account per service, passed in as secrets, never stored in the repo (see
  `.env.example`).

Layout: the IaC project files plus a README describing how to provision and tear down each environment.
