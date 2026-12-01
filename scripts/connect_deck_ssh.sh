#!/usr/bin/env bash
# Helper to prepare a dedicated SSH keypair + Colab Secrets snippet for reaching this host from Colab.
# Does NOT send keys anywhere; prints the exact JSON + public key for the user to authorize locally.
set -euo pipefail

KEY_PATH="${HOME}/.ssh/inkling_colab_ed25519"
HOST_ALIAS="${1:-deck}"
SSH_USER="${USER:-$(whoami)}"
SSH_PORT="${SSH_PORT:-22}"

mkdir -p "${HOME}/.ssh"
chmod 700 "${HOME}/.ssh"

if [[ ! -f "${KEY_PATH}" ]]; then
  echo "Generating dedicated Ed25519 keypair at ${KEY_PATH}..."
  ssh-keygen -t ed25519 -N "" -C "inkling-colab-agent@${HOST_ALIAS}" -f "${KEY_PATH}" >/dev/null
else
  echo "Reusing existing keypair at ${KEY_PATH}"
fi

PUB_KEY="$(cat "${KEY_PATH}.pub")"
if ! grep -Fq "${PUB_KEY}" "${HOME}/.ssh/authorized_keys" 2>/dev/null; then
  echo "${PUB_KEY}" >> "${HOME}/.ssh/authorized_keys"
  chmod 600 "${HOME}/.ssh/authorized_keys"
  echo "Added public key to ~/.ssh/authorized_keys"
fi

TARGET_HOST="<YOUR_PUBLIC_OR_TAILSCALE_OR_CLOUDFLARE_HOSTNAME>"
PROXY_CMD=""

if command -v tailscale >/dev/null 2>&1; then
  TS_IP="$(tailscale ip -4 2>/dev/null | head -n 1 || true)"
  if [[ -n "${TS_IP}" ]]; then
    TARGET_HOST="${TS_IP}"
    echo "Detected Tailscale IPv4: ${TS_IP}"
  fi
fi

cat <<EOF

====================================================================
Colab Secrets Setup for '${HOST_ALIAS}'
====================================================================
1. Ensure sshd is running on this machine (e.g. 'sudo systemctl enable --now sshd').
2. If this PC is behind home NAT, expose SSH via EITHER:
   - Cloudflare Tunnel SSH (recommended for Colab):
     cloudflared tunnel --url ssh://localhost:${SSH_PORT}
     (or a named tunnel hostname like ssh.yourdomain.com)
     Then set "proxy_command": "cloudflared access ssh --hostname %h" in SSH_HOSTS_JSON.
   - Or Tailscale / public SSH hostname.

3. In Google Colab -> Secrets (key icon on left sidebar), add:

   Secret name: SSH_PRIVATE_KEY
   Secret value: contents of ${KEY_PATH}
   (run: cat ${KEY_PATH})

   Secret name: SSH_HOSTS_JSON
   Secret value:
   {
     "${HOST_ALIAS}": {
       "host": "${TARGET_HOST}",
       "user": "${SSH_USER}",
       "port": ${SSH_PORT},
       "proxy_command": "${PROXY_CMD}",
       "notes": "Main workstation (Spade-Bot, Blender, modding)",
       "projects": {
         "spade_bot": "~/Spade-Bot",
         "blender": "~/Blender"
       }
     }
   }
====================================================================
EOF
