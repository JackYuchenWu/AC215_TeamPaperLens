# Deployment: GPU VM and model server

The full runbook with costs is PLAN_V2.md section 7. This folder holds the scripts.

| Script | Runs where | Does |
|---|---|---|
| `create_vm.sh` | laptop | one-time: static IP, firewall rule for port 80, the L4 VM (tries us-east1 zones in order) |
| `startup.sh` | VM, every boot | installs Docker and the NVIDIA container toolkit if missing, creates the `dishmatch` Docker network |
| `tunnel.sh` | laptop | forwards the model server ports to `localhost:8001` (vLLM) and `localhost:8002` (d1-server) |
| `demo_up.sh` | VM | starts the model server and the app on port 80 for grading |

## First deployment of the model server

```bash
# laptop: copy the model server to the VM (the repo is private, so no git clone on the VM); GCP_ZONE from .env
gcloud compute scp --recurse src/model-server dishmatch-gpu:~/ --zone "$GCP_ZONE"
gcloud compute ssh dishmatch-gpu --zone "$GCP_ZONE"
# on the VM
sudo mkdir -p /opt/dishmatch/src && sudo mv ~/model-server /opt/dishmatch/src/ && cd /opt/dishmatch
sudo cp src/model-server/.env.example src/model-server/.env     # then set MODEL_API_KEY
sudo docker network inspect dishmatch >/dev/null 2>&1 || sudo docker network create dishmatch
sudo docker compose -f src/model-server/docker-compose.yml up -d --build
# first start downloads about 12 GB of weights; watch with:
sudo docker compose -f src/model-server/docker-compose.yml logs -f
curl -s localhost:8001/health; curl -s localhost:8002/health
```

Later deployments: `make vm-start`, then the containers come back on their own.

## Daily

```bash
make vm-start
make tunnel        # separate terminal, keep open
make up
make vm-stop
```

## Cost guard

A nightly instance schedule stops the VM at 02:00 America/New_York (PLAN_V2.md 7.2 step 4).
Check `make vm-status` before leaving for the day.
