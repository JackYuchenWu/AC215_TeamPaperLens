# Kubernetes deployment

The web and API containers run on a GKE Autopilot cluster behind a load balancer. Manifests are in
`base/`.

## Deploy

```bash
bash src/deployment/k8s/setup_gke.sh   # once, as project owner
bash src/deployment/k8s/deploy.sh      # build, push, roll out
kubectl -n dishmatch get deploy,hpa,pods,ingress
```

`setup_gke.sh` prints `GCP_WIF_PROVIDER` and `GCP_DEPLOY_SA`. Set them as GitHub repository variables
so CD can deploy.

## Scaling

Manual (the HPA is detached first so it does not undo the change):

```bash
kubectl -n dishmatch patch hpa api --type merge -p '{"spec":{"scaleTargetRef":{"name":"api-paused"}}}'
kubectl -n dishmatch scale deploy/api --replicas=5
kubectl -n dishmatch scale deploy/api --replicas=2
kubectl -n dishmatch patch hpa api --type merge -p '{"spec":{"scaleTargetRef":{"name":"api"}}}'
```

Automatic, under load (api 2–6 pods, web 2–4):

```bash
kubectl apply -f src/deployment/k8s/loadtest.yaml
kubectl -n dishmatch get hpa api -w
kubectl delete -f src/deployment/k8s/loadtest.yaml
```

`bash src/deployment/k8s/scale_demo.sh` runs both and saves a log. Results:
[docs/ms5/scaling](../../../docs/ms5/scaling/README.md).
