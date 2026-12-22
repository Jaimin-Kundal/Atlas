#!/usr/bin/env bash
# One-time setup of the M8 server (EC2 t3.small, Ubuntu 26.04 "resolute", x86_64; ADR-011/024).
# Safe to re-run: every step checks whether it is already done. Run as `ubuntu` (uses sudo).
#   scp infra/deploy/server_setup.sh ubuntu@<host>:~ && ssh ubuntu@<host> 'bash ~/server_setup.sh'
#
# 1. security updates installed automatically (unattended-upgrades)
# 2. Docker Engine + Compose plugin from Docker's official apt repository
# 3. 2 GB swap file, kept across reboots, swappiness 10 (absorbs spikes only; ADR-011 memory plan)
# Nothing secret is written here; the app's settings file is created separately (mode 600).
set -euo pipefail

. /etc/os-release
[[ "$(uname -m)" == "x86_64" ]] || { echo "expected x86_64 (t3.small, ADR-024)" >&2; exit 1; }

echo "==> 1. packages and automatic security updates"
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q ca-certificates curl unattended-upgrades
sudo tee /etc/apt/apt.conf.d/20auto-upgrades >/dev/null <<'EOF'
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Unattended-Upgrade "1";
EOF

echo "==> 2. Docker (official repository, ${VERSION_CODENAME})"
if ! command -v docker >/dev/null; then
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q docker-ce docker-ce-cli containerd.io \
    docker-buildx-plugin docker-compose-plugin
fi
sudo systemctl enable --now docker containerd
id -nG ubuntu | grep -qw docker || sudo usermod -aG docker ubuntu

echo "==> 3. 2 GB swap file"
if ! swapon --show=NAME --noheadings | grep -qx /swapfile; then
  [[ -f /swapfile ]] || sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
fi
grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-atlas-swap.conf >/dev/null
sudo sysctl -q --system

echo "==> done"
docker --version
docker compose version
free -h | sed -n '1,3p'
df -h / | tail -1
echo "log out and back in (or reboot) for the docker group to apply to ubuntu"
