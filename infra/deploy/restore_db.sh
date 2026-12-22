#!/usr/bin/env bash
# Restore a dump into the production stack's database (M8). Replaces its current contents.
#   infra/deploy/restore_db.sh <dump-file>
# On the server it goes through prod.sh (the server's settings file). ATLAS_REHEARSAL=1 uses the
# local rehearsal instead (compose.prod.yaml with the laptop's development settings).
set -euo pipefail
dump="${1:?usage: restore_db.sh <dump-file>}"
cd "$(dirname "$0")/../.."
if [[ "${ATLAS_REHEARSAL:-0}" == "1" ]]; then
  compose=(docker compose -f infra/compose.prod.yaml)
else
  compose=(infra/deploy/prod.sh)
fi
"${compose[@]}" up -d --wait db
"${compose[@]}" exec -T db \
  sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists --no-owner --no-privileges --exit-on-error' < "$dump"
"${compose[@]}" exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "ANALYZE"'
"${compose[@]}" exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "select o.slug, count(*) from documents d join organizations o on o.id = d.organization_id group by o.slug order by 1"'
