# Scaling evidence (MS5, objective 1)

This folder holds the recorded runs of [`src/deployment/k8s/scale_demo.sh`](../../../src/deployment/k8s/scale_demo.sh)
against the GKE cluster, plus screenshots taken during them.

```bash
bash src/deployment/k8s/scale_demo.sh          # writes scale_demo_<UTC time>.log into this folder
```

Each log records the following, with timestamps:

1. **Manual scaling.** The HPA is detached, the api tier goes from 2 to 5 pods and back to 2 with
   `kubectl scale`, then the HPA is reattached. The log has the commands and the pod lists after each
   step.
2. **Automatic scaling.** An in-cluster k6 job (60 virtual users, about 5 minutes) loads the API. The
   log has the HPA's CPU and replica count every 15 seconds, then the scale-down 2 minutes after the
   load stops, and finally `kubectl describe hpa` and the scaling events.

Screenshots to add next to the logs:

- `hpa_watch.png`: `kubectl -n dishmatch get hpa api -w` while the load test runs
- `workloads.png`: the GKE console (Kubernetes Engine → Workloads → api) with the pod count graph
