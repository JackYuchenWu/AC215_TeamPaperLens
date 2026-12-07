# Kubernetes deployment (GKE)

The public app runs on a **GKE Autopilot** cluster: two Deployments behind a Google Cloud load balancer.
The two GPU model services stay on Cloud Run, where they scale to zero. A GKE GPU node pool would bill
for an idle L4 around the clock.

```
                      Internet
                         │  http://<dishmatch-ip>   (global static IP, Ingress → Google Cloud HTTP LB)
              ┌──────────▼───────────┐
              │  Service web (NEG)   │  HPA 2–4 pods, CPU 70%
              │  nginx + React build │  /api/*, /health, /docs → api
              └──────────┬───────────┘
              ┌──────────▼───────────┐
              │  Service api :8000   │  HPA 2–6 pods, CPU 60%
              │  FastAPI backend     │  Workload Identity → dishmatch-api@ service account
              └───────┬────────┬─────┘
       identity token │        │ identity token
            ┌─────────▼──┐  ┌──▼──────────┐
            │ scorer (L4)│  │ reader (L4) │   Cloud Run, private, scale to zero
            └────────────┘  └─────────────┘
```

| File | What it is |
|---|---|
| `base/namespace.yaml` | namespace `dishmatch` |
| `base/api.yaml` | ServiceAccount (Workload Identity), Deployment, Service for the API |
| `base/web.yaml` | Deployment and Service for nginx and the frontend, BackendConfig (600 s LB timeout, health check) |
| `base/ingress.yaml` | GCE Ingress on the static IP `dishmatch-ip` |
| `base/autoscaling.yaml` | HorizontalPodAutoscalers and PodDisruptionBudgets for both tiers |
| `deploy.sh` | builds and pushes the images, writes a per-deploy overlay (image tags, ConfigMap with the model URLs), applies, waits, smoke-tests the public URL |
| `setup_gke.sh` | one-time setup: cluster, static IP, Workload Identity, secret, GitHub Actions access (Workload Identity Federation) |
| `loadtest.yaml` | k6 load generator Job used by the scaling demo |
| `scale_demo.sh` | manual and automatic scaling demo; writes a timestamped log to `docs/ms5/scaling/` |

## Prerequisites

- `gcloud` (logged in, with `gke-gcloud-auth-plugin`) and `kubectl` 1.27 or later, which includes kustomize
- the Cloud Run setup in [`../README.md`](../README.md): bucket, Artifact Registry, service accounts,
  the `model-api-key` secret, and the scorer and reader services
- **project owner** rights for the one-time `setup_gke.sh`

## One-time setup

```bash
bash src/deployment/k8s/setup_gke.sh
```

The script creates the Autopilot cluster `dishmatch` (us-central1) and the static IP `dishmatch-ip`. It
then binds the `dishmatch/dishmatch-api` Kubernetes service account to `dishmatch-api@`, so the pods can
call the private Cloud Run models, and copies `model-api-key` from Secret Manager into a Kubernetes
Secret.

It also creates the `github-deployer@` service account and a Workload Identity Federation provider
that trusts only this repository. At the end it prints two values. Store them as **GitHub repository
variables**: `GCP_WIF_PROVIDER` and `GCP_DEPLOY_SA`. Until they are set, the CD and ML workflows skip
their cloud steps.

## Deploy

On every merge to `main`, CD runs this automatically (see `.github/workflows/cd.yml`). By hand:

```bash
bash src/deployment/k8s/deploy.sh                     # Cloud Build, tag = git commit
BUILDER=docker bash src/deployment/k8s/deploy.sh      # local Docker build
SKIP_BUILD=1 TAG=<sha> bash src/deployment/k8s/deploy.sh
DRY_RUN=1 bash src/deployment/k8s/deploy.sh           # print the rendered manifests only
```

The rollout is a rolling update with `maxUnavailable: 0`, so the old pods serve traffic until the new
ones pass their readiness probe. To roll back:

```bash
kubectl -n dishmatch rollout undo deploy/api
kubectl -n dishmatch rollout undo deploy/web
```

The probes call `/api/version`, not `/health`. `/health` pings the GPU services and would keep them
awake.

## Scaling

The cluster scales on two levels. HPAs scale the pods (api 2–6, web 2–4). Autopilot adds or removes
nodes to fit the pods' resource requests.

Manual scaling: the HPA owns the replica count, so detach it first, scale, then reattach it.

```bash
kubectl -n dishmatch patch hpa api --type merge -p '{"spec":{"scaleTargetRef":{"name":"api-paused"}}}'
kubectl -n dishmatch scale deploy/api --replicas=5        # up
kubectl -n dishmatch get pods -l app=api -w
kubectl -n dishmatch scale deploy/api --replicas=2        # down
kubectl -n dishmatch patch hpa api --type merge -p '{"spec":{"scaleTargetRef":{"name":"api"}}}'
```

Automatic scaling under load:

```bash
kubectl apply -f src/deployment/k8s/loadtest.yaml         # k6, 60 virtual users for ~5 min
kubectl -n dishmatch get hpa api -w                       # CPU% rises, REPLICAS 2 → up to 6, then back to 2
kubectl delete -f src/deployment/k8s/loadtest.yaml
```

`bash src/deployment/k8s/scale_demo.sh` runs both parts and records every command, the HPA state every
15 seconds and the HPA events in `docs/ms5/scaling/scale_demo_<time>.log`. The evidence for the
milestone is in [`docs/ms5/scaling/`](../../../docs/ms5/scaling/).

## Operations

```bash
kubectl -n dishmatch get deploy,hpa,pods,ingress
kubectl -n dishmatch logs -l app=api --tail=50
kubectl -n dishmatch top pods
gcloud compute addresses describe dishmatch-ip --global --format 'value(address)'   # public IP
```

Cost: Autopilot bills only the pods' requests. That is 4 pods (2 × api at 0.5 vCPU / 1 GiB, 2 × web at
0.1 vCPU / 128 MiB), about $2.50 per day. The cluster fee is covered by GKE's free tier credit for one
Autopilot cluster. After the showcase, delete everything with
`gcloud container clusters delete dishmatch --region us-central1` and
`gcloud compute addresses delete dishmatch-ip --global`.
