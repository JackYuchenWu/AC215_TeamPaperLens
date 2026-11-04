#!/usr/bin/env bash
# Run ON THE VM: start the model server, then the app on port 80 (demo / grading).
# Expects the repo at /opt/dishmatch with src/model-server/.env and ./.env in place.
set -euo pipefail
cd /opt/dishmatch
sudo docker network inspect dishmatch >/dev/null 2>&1 || sudo docker network create dishmatch
sudo docker compose -f src/model-server/docker-compose.yml up -d
DISHMATCH_NET_EXTERNAL=true FRONTEND_PORT=80 \
VLLM_URL=http://vllm:8000/v1 SCORER_URL=http://scorer:8000 \
sudo -E docker compose up -d --build
echo "frontend: http://$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip)/"
