# Deployment

- `k8s/`: the web and API containers on GKE. See [k8s/README.md](k8s/README.md).
- `cloudrun/`: the two GPU model services on Cloud Run.

```bash
make cloudrun-setup          # once, as project owner
make cloudrun-stage-reader   # copy the reader weights into the bucket
make cloudrun-scorer
make cloudrun-reader
make cloudrun-status
```
