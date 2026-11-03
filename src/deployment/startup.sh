#!/bin/bash
# GPU VM startup script for the Dish-to-Menu Matcher model server.
# Runs as root on every boot (Compute Engine metadata "startup-script"); idempotent.
# Base image: deeplearning-platform-release / common-cu129-ubuntu-2404-nvidia-580
#   (Ubuntu 24.04, NVIDIA driver 580 preinstalled, Docker preinstalled).
set -euo pipefail
log() { echo "[dishmatch-startup] $*"; }

# 1. Docker
if ! command -v docker >/dev/null 2>&1; then
  log "installing docker"
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker

# 2. NVIDIA container toolkit (lets containers use the GPU)
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  log "installing nvidia container toolkit"
  keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  [ -f "$keyring" ] || curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o "$keyring"
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed "s#deb https://#deb [signed-by=$keyring] https://#g" \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update && apt-get install -y --no-install-recommends nvidia-container-toolkit
fi
if ! grep -q '"nvidia"' /etc/docker/daemon.json 2>/dev/null; then
  log "configuring docker nvidia runtime"
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
fi

# 3. Shared Docker network (model server and app join it) and app directory
docker network inspect dishmatch >/dev/null 2>&1 || docker network create dishmatch
mkdir -p /opt/dishmatch

# 4. If the model server was deployed before, its containers restart on their own
#    (restart: unless-stopped). Nothing else to do.
log "ready. GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'not visible yet')"
