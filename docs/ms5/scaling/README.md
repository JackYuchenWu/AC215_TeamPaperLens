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

## Results: run of 7 December 2026 ([`scale_demo_20261207T043517Z.log`](scale_demo_20261207T043517Z.log))

The run used the GKE Autopilot cluster `dishmatch` (us-central1), image `api:bc5a5530c521`.

**Manual scaling.** The api Deployment went from 2 to 5 pods (`kubectl scale deploy/api --replicas=5`).
All 5 were ready about 20 seconds later; Autopilot added a node for the 3 new pods. Then it went back
to 2 pods (`--replicas=2`), after which the HPA was reattached.

**Automatic scaling** (HPA target 60% CPU of the 500m request, min 2, max 6). A k6 job ramped up to 60
virtual users for 5 minutes against the api Service.

| Time (UTC) | HPA CPU | Replicas | Event |
|---|---|---|---|
| 04:36:02 | 1% | 2 | load starts |
| 04:36:50 | 169% | 2 → 4 | `New size: 4; reason: cpu resource utilization above target` |
| 04:37:22 | 111% | 4 → 6 | `New size: 6`, the configured maximum |
| 04:37:39 – 04:41:08 | 121–141% | 6 | the 6 pods share the load, 500–880m CPU each |
| 04:41:25 | 3% | 6 | load ends; the 2-minute scale-down window starts |
| 04:43:35 | 0% | 6 → 5 | `New size: 5; reason: ... below target` |
| 04:44:41 | 0% | 5 → 4 | at most one pod removed per minute (scale-down policy) |
| 04:45:28 | 0% | 4 → 3 | `New size: 3`; the log ends here. The HPA keeps stepping down to its minimum of 2 |

k6 result: **470,282 requests (1,568/s), 0 failed**. Latency: average 22.5 ms, p95 102 ms, p99 210 ms.
No request failed while pods were added and removed.

Screenshots to add next to the logs:

- `hpa_watch.png`: `kubectl -n dishmatch get hpa api -w` while the load test runs
- `workloads.png`: the GKE console (Kubernetes Engine → Workloads → api) with the pod count graph
