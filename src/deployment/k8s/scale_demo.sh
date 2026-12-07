#!/usr/bin/env bash
# Scaling demonstration for MS5, objective 1. Prints every command it runs and records the
# cluster's state, with timestamps, in docs/ms5/scaling/scale_demo_<time>.log (commit that log).
#
#   bash src/deployment/k8s/scale_demo.sh            # manual + automatic parts (about 12 minutes)
#   bash src/deployment/k8s/scale_demo.sh manual     # only the manual part
#   bash src/deployment/k8s/scale_demo.sh auto       # only the load test
#
# Part 1, manual: `kubectl scale` the api tier from 2 to 5 pods and back down to 2. The api Deployment
#   is normally driven by a HorizontalPodAutoscaler, which would undo a manual change, so the HPA is
#   detached first (its scaleTargetRef pointed at a name that does not exist) and reattached after.
# Part 2, automatic: an in-cluster k6 job (loadtest.yaml) loads the api; the HPA adds pods as CPU
#   passes 60% and removes them two minutes after the load stops.
set -euo pipefail
cd "$(dirname "$0")/../../.."
NS=dishmatch
K8S=src/deployment/k8s
MODE="${1:-all}"
mkdir -p docs/ms5/scaling
LOG="docs/ms5/scaling/scale_demo_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1

run() { echo; echo "\$ $*"; "$@"; }
snap() {
  echo; echo "--- $(date -u +%H:%M:%S) $1"
  kubectl -n "$NS" get hpa api -o custom-columns='HPA:.metadata.name,MIN:.spec.minReplicas,MAX:.spec.maxReplicas,CURRENT:.status.currentReplicas,DESIRED:.status.desiredReplicas,CPU%:.status.currentMetrics[0].resource.current.averageUtilization' --no-headers
  kubectl -n "$NS" get deploy api --no-headers
  kubectl -n "$NS" top pods -l app=api --no-headers 2>/dev/null || true
}
watch_for() {   # watch_for <seconds> <label>: a snapshot every 15 s
  local end=$((SECONDS + $1))
  while [ "$SECONDS" -lt "$end" ]; do snap "$2"; sleep 15; done
}

echo "Scaling demo on $(kubectl config current-context), $(date -u)"
run kubectl -n "$NS" get deploy,hpa,pods -o wide

if [ "$MODE" = all ] || [ "$MODE" = manual ]; then
  echo; echo "===== Part 1: manual scaling ====="
  echo "# take manual control: detach the HPA from the api Deployment"
  run kubectl -n "$NS" patch hpa api --type merge -p '{"spec":{"scaleTargetRef":{"name":"api-paused"}}}'
  run kubectl -n "$NS" scale deploy/api --replicas=5
  run kubectl -n "$NS" rollout status deploy/api --timeout=5m
  snap "after scaling up to 5"
  run kubectl -n "$NS" get pods -l app=api -o wide
  run kubectl -n "$NS" scale deploy/api --replicas=2
  sleep 20
  snap "after scaling down to 2"
  run kubectl -n "$NS" get pods -l app=api -o wide
  echo "# hand control back to the HPA"
  run kubectl -n "$NS" patch hpa api --type merge -p '{"spec":{"scaleTargetRef":{"name":"api"}}}'
fi

if [ "$MODE" = all ] || [ "$MODE" = auto ]; then
  echo; echo "===== Part 2: automatic scaling under load (HPA, target 60% CPU) ====="
  kubectl -n "$NS" delete job loadtest --ignore-not-found >/dev/null
  run kubectl apply -f "$K8S/loadtest.yaml"
  watch_for 330 "under load"
  run kubectl -n "$NS" logs job/loadtest --tail=40
  echo "# load finished: the HPA scales down after its 2-minute stabilization window"
  watch_for 240 "after the load"
  run kubectl -n "$NS" describe hpa api
  run kubectl -n "$NS" get events --field-selector involvedObject.name=api --sort-by=.lastTimestamp
  run kubectl delete -f "$K8S/loadtest.yaml" --ignore-not-found
fi

echo; echo "log written to $LOG"
