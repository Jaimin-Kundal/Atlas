#!/usr/bin/env bash
# Copy a release from the laptop to the server over SSH (M8, ADR-011/024). Nothing is built or
# indexed on the server.
#   infra/deploy/ship.sh ubuntu@<elastic-ip>
#
# Copies: the backend image (docker save | ssh docker load, ~520 MB compressed), the compose and
# Caddy files and deploy scripts, the built frontend, the benchmark results, the database dump
# and the stored originals (data/storage, uploaded to S3 on the server by scripts.upload_storage).
# Never copies secrets: the server's settings file is created on the server (mode 600).
# Before running: `cd frontend && npm run build`, `infra/deploy/dump_db.sh`, and the image
# tagged atlas-backend:prod (`docker tag atlas-backend:dev atlas-backend:prod`).
set -euo pipefail
host="${1:?usage: ship.sh user@host}"
cd "$(dirname "$0")/../.."

for f in frontend/dist/index.html data/deploy/atlas.dump; do
  [[ -f "$f" ]] || { echo "missing $f (see the header of this script)" >&2; exit 1; }
done
[[ "$(docker image inspect atlas-backend:prod --format '{{.Architecture}}')" == "amd64" ]] \
  || { echo "atlas-backend:prod must be an amd64 image (t3.small, ADR-024)" >&2; exit 1; }

echo "==> image"
docker save atlas-backend:prod | gzip -1 | ssh "$host" 'gunzip | docker load'

echo "==> files"
ssh "$host" 'mkdir -p ~/atlas/infra/deploy ~/atlas/frontend ~/atlas/evaluation ~/atlas/data/deploy'
rsync -az --delete infra/compose.prod.yaml infra/Caddyfile.prod "$host:~/atlas/infra/"
rsync -az --delete infra/deploy/ "$host:~/atlas/infra/deploy/"
rsync -az --delete frontend/dist/ "$host:~/atlas/frontend/dist/"
rsync -az --delete evaluation/results/ "$host:~/atlas/evaluation/results/"
rsync -az data/deploy/atlas.dump "$host:~/atlas/data/deploy/"
[[ -d data/storage ]] && rsync -az data/storage/ "$host:~/atlas/data/storage/"
echo "done: on the server, run ~/atlas/infra/deploy/prod.sh up -d"
