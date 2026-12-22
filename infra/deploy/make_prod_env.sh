#!/usr/bin/env bash
# Create the server's settings file with fresh random secrets (M8.3). Run ON THE SERVER, once.
#   ~/atlas/infra/deploy/make_prod_env.sh <domain> <bucket> <region>
#
# Writes /home/ubuntu/atlas/prod.env (ATLAS_ENV_FILE overrides), mode 600 from the start, and
# refuses to overwrite an existing file. Prints variable names only, never values. GOOGLE_API_KEY
# is left empty, to be pasted in by hand.
set -euo pipefail
domain="${1:?usage: make_prod_env.sh <domain> <bucket> <region>}"
bucket="${2:?usage: make_prod_env.sh <domain> <bucket> <region>}"
region="${3:?usage: make_prod_env.sh <domain> <bucket> <region>}"
target="${ATLAS_ENV_FILE:-/home/ubuntu/atlas/prod.env}"
[[ -e "$target" ]] && { echo "$target already exists; not overwriting it." >&2; exit 1; }

secret() { python3 -c "import secrets; print(secrets.token_urlsafe($1))"; }

umask 077
cat > "$target" <<EOF
POSTGRES_USER=atlas
POSTGRES_PASSWORD=$(secret 32)
POSTGRES_DB=atlas
JWT_SECRET=$(secret 48)
JWT_EXPIRE_MINUTES=60
SEED_ADMIN_PASSWORD=$(secret 24)
SEED_MEMBER_PASSWORD=$(secret 24)
GOOGLE_API_KEY=
STORAGE_BACKEND=s3
S3_BUCKET=$bucket
S3_REGION=$region
ATLAS_SITE_ADDRESS=$domain
EOF
chmod 600 "$target"
echo "created $target (mode $(stat -c %a "$target")) with generated POSTGRES_PASSWORD, JWT_SECRET,"
echo "SEED_ADMIN_PASSWORD, SEED_MEMBER_PASSWORD; GOOGLE_API_KEY is empty (fill it in yourself)."
