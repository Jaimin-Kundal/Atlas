#!/usr/bin/env bash
# Run docker compose for the production stack with its settings file (M8).
#   infra/deploy/prod.sh up -d          infra/deploy/prod.sh ps          infra/deploy/prod.sh logs api
#
# ATLAS_ENV_FILE points at the server's settings file (default /home/ubuntu/atlas/prod.env,
# mode 600, never in the repository). It is used twice: as each service's env_file, and with
# --env-file for the values compose.prod.yaml itself reads (ATLAS_SITE_ADDRESS).
set -euo pipefail
env_file="${ATLAS_ENV_FILE:-/home/ubuntu/atlas/prod.env}"
[[ -r "$env_file" ]] || { echo "settings file not readable: $env_file" >&2; exit 1; }
export ATLAS_ENV_FILE="$env_file"
cd "$(dirname "$0")/../.."
exec docker compose --env-file "$env_file" -f infra/compose.prod.yaml "$@"
