#!/usr/bin/env bash
# Dump the indexed database from the local dev stack (M8): the server never indexes anything.
#   infra/deploy/dump_db.sh [out-file]       (default: data/deploy/atlas.dump)
# Custom format (-Fc): compressed, restorable with pg_restore. Credentials stay inside the
# container (its own POSTGRES_* variables); nothing secret is printed.
set -euo pipefail
out="${1:-data/deploy/atlas.dump}"
mkdir -p "$(dirname "$out")"
docker compose -f infra/compose.yaml exec -T db \
  sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc --no-owner --no-privileges' > "$out"
echo "wrote $out ($(du -h "$out" | cut -f1))"
