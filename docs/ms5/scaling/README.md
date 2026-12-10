# Scaling evidence

Log: [`scale_demo_20261207T043517Z.log`](scale_demo_20261207T043517Z.log), recorded with
`bash src/deployment/k8s/scale_demo.sh` on 7 December 2026.

## Manual scaling

```bash
kubectl -n dishmatch scale deploy/api --replicas=5
kubectl -n dishmatch scale deploy/api --replicas=2
```

The api Deployment went from 2 to 5 pods, all ready after about 20 seconds, then back to 2.

## Automatic scaling

A k6 load test (60 virtual users, 5 minutes) ran against the API. The HPA targets 60% CPU, with 2 to
6 pods.

| Time (UTC) | CPU | Replicas |
|---|---|---|
| 04:36:02 | 1% | 2 (load starts) |
| 04:36:50 | 169% | 2 → 4 |
| 04:37:22 | 111% | 4 → 6 |
| 04:41:25 | 3% | 6 (load ends) |
| 04:43:35 | 0% | 6 → 5 |
| 04:44:41 | 0% | 5 → 4 |
| 04:45:28 | 0% | 4 → 3 |

k6 sent 470,282 requests with 0 failures.
