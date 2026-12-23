# Milestone 8: AWS release on the Free plan

**Status:** merged to `main`. 8.0–8.3 and public demo access done (live at https://atlas-demo.duckdns.org); 8.4 open.
Cost: ≈ $21.5/month of credit (ADR-024); the $100 credit expires 17 Jun 2027.

## Step 0: local rehearsal of the production stack (20 Dec 2026, laptop x86_64, 12 CPUs)

`infra/compose.prod.yaml` with its memory limits (db 448m, api 704m, worker 512m, caddy 96m =
1.75 GiB), plain HTTP, database restored with `infra/deploy/dump_db.sh` + `restore_db.sh`.

| Check | Result |
|---|---|
| Restore into an empty volume | ibm-demo 1,144 and wix-demo 500 documents; migrations a no-op |
| Load: 4 users × up to 28 retrievals in 60 s + 5 admin uploads | 112/112 retrievals OK, 5/5 uploads `succeeded` |
| Retrieval latency (laptop, not the server) | P50 281.7 ms, P95 531.9 ms with indexing running; P50 111.8 / P95 164.1 ms without |
| Peak memory | api 392.4, worker 383.4, db 98.9, caddy 15.9 MiB; sum 890.6 MiB |
| OOM kills / restarts | none |
| Image | `atlas-backend:prod` amd64, 519 MB gzip-compressed |

**Bug found and fixed:** on a fresh named volume uploads failed with HTTP 500 (root-owned volume,
app runs as uid 1000). `infra/backend.Dockerfile` now creates the storage folder owned by the app
user.

## 8.1: console setup (20 Dec 2026)

Root MFA + IAM billing access; IAM user `atlas-admin` (MFA, no access keys); budget
`atlas-monthly` ($25, alerts $5 / $15 / $25 actual and $25 forecast); Free Tier alerts on; bucket
`atlas-demo-63409c07` (ap-south-1, not public, HTTPS-only policy
`infra/deploy/s3-bucket-policy.json`); role `atlas-ec2-role` with only
`infra/deploy/iam-ec2-policy.json`. **Open:** add the Charge type = Usage filter to the budget
now that the instance has billed usage.

## 8.2: EC2 server (21 Dec 2026)

| Resource | Setting |
|---|---|
| Instance `atlas-demo` | t3.small, Ubuntu 26.04.1 LTS x86_64, ap-south-1b, CPU credits standard |
| Disk | 16 GiB gp3, encrypted |
| Access | key pair `atlas-key` (laptop only); SG: 22 from the laptop's IPv4 /32, 80/443 public |
| IAM | instance profile `atlas-ec2-role`; IMDSv2 only |
| Address | Elastic IP `43.205.19.165`, `atlas-demo.duckdns.org` |

Setup with `infra/deploy/server_setup.sh` + one reboot: Docker 29.10.2 / Compose v5.8.1, 2 GiB
swap, unattended security upgrades; re-run is a no-op.

**Problem found:** the console's "My IP" filled in the browser's IPv6 address, so SSH over IPv4
timed out. Fixed with the laptop's IPv4 /32. If the ISP changes that address, SSH times out again
and the rule needs updating.

## 8.3: deploy and HTTPS (22 Dec 2026)

SSH timed out again at first: the laptop's ISP had changed its IPv4 address, so I updated the
SSH rule to the new /32.

| Step | Result |
|---|---|
| Containers → instance role | IMDSv2 token from inside a container: HTTP 200 (no hop-limit change needed) |
| `ship.sh` | image `d86c78341ab0` loaded on the server (same ID as built), files, dump, 1,644 originals; 25.6 min over the laptop's link (≈ 0.5 MB/s) |
| `make_prod_env.sh` | `~/atlas/prod.env`, mode 600, fresh secrets; `GOOGLE_API_KEY` filled in by hand on the server |
| `restore_db.sh` | ibm-demo 1,144 and wix-demo 500 documents |
| `scripts.upload_storage` | 1,644 uploaded, 0 skipped, 47.8 s; bucket listing: 1,644 objects, 6.9 MB, SSE AES256 |
| `scripts.seed_demo` | 4 demo accounts updated with the new passwords (dev passwords no longer work) |
| `prod.sh up -d --wait` | db, api, worker, caddy healthy; 0 restarts, no OOM |
| HTTPS | Let's Encrypt certificate (issuer YE1, expires 22 Mar 2027, auto-renewed); HTTP → 308 to HTTPS; HSTS and CSP headers present |
| `/api/health` | `{"status":"ok","database":"ok","pgvector":"1.0.0"}` |
| Live login + `/retrieve` (public URL, from the server) | wrong password 401; both member logins 200; keyword/semantic/hybrid 5 results each, 35–85 ms (first semantic query 902 ms: model load) |
| Memory after start | api 202, worker 135, db 68, caddy 16 MiB; host 974 MiB available, swap unused |
| Real answers (IBM member, in the browser) | `GOOGLE_API_KEY` set, api recreated; answers working in the browser; api log: 5 × `POST /search` 200 in the last 30 min |

## Public demo access (23 Dec 2026, ADR-025)

Local checks:

| Check | Result |
|---|---|
| Backend tests, ruff, mypy | 289 passed, 1 deselected (`cloud`); clean |
| Frontend tests, lint, build | 21 passed; clean |
| Production compose file, separate project, real Caddy | `GET /auth/demo` lists both workspaces; unknown workspace 404 |
| 13 login requests in a minute from one machine, 12 with different faked `X-Forwarded-For` values | first 10 processed, last 3 → 429; all counted under one real address |
| A second machine in the same minute | 200 |

Deployed the same day (commit `71be310`). Only the image files the server lacked were sent
(≈ 77 KB); the loaded image has the same ID as the one built, `5d37f6dd571f`. The previous version
stays on the server as `atlas-backend:prod-prev` and `~/atlas/data/deploy/prev/`.

Live checks from the public URL (no Gemini calls):

| Check | Result |
|---|---|
| Demo login, both workspaces | 200, role member; 1,144 and 500 documents |
| Hybrid `/retrieve`, source link | 200 with 5 results; 200 |
| Other workspace's document, both directions | 404 |
| Visitor delete / no token / unknown workspace | 403 / 401 / 404 |
| 12 logins in a minute with faked `X-Forwarded-For` | 10 × 200, then 429 with `Retry-After` |
| Counter key | the laptop's real public address, not Docker's gateway |
| Containers | all healthy, 0 restarts, no OOM; api 407 of 704 MiB |

Not checked live: an AI search as a demo visitor (it would call Gemini).

## 8.4: live checks

Not done yet.
