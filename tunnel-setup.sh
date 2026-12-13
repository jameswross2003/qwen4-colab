#!/usr/bin/env bash
# One-time: create a persistent, remotely-managed Cloudflare Tunnel + DNS record for the endpoint,
# save its connector token, and generate the API key the server will require.
# Idempotent: re-running reuses the existing tunnel and record.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"; source "$DIR/common.env"
mkdir -p "$SECRETS"; chmod 700 "$SECRETS"
ACCOUNT_ID="${CF_ACCOUNT_ID:?set CF_ACCOUNT_ID in config.env (Cloudflare dashboard > account home > Account ID)}"
ZONE_NAME="${PUBLIC_HOST#*.}"

# Auth: CLOUDFLARE_API_TOKEN if set, else wrangler's OAuth token (run `npx wrangler login` if expired).
TOKEN="${CLOUDFLARE_API_TOKEN:-$(sed -nE 's/^oauth_token *= *"(.*)"/\1/p' "$HOME/Library/Preferences/.wrangler/config/default.toml")}"
api() { curl -fsS -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" "$@"; }
CF=https://api.cloudflare.com/client/v4
j() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

# 1. Tunnel
TID=$(api "$CF/accounts/$ACCOUNT_ID/cfd_tunnel?name=$TUNNEL_NAME&is_deleted=false" | j "d['result'][0]['id'] if d['result'] else ''")
if [[ -z "$TID" ]]; then
  TID=$(api -X POST "$CF/accounts/$ACCOUNT_ID/cfd_tunnel" \
        -d "{\"name\":\"$TUNNEL_NAME\",\"config_src\":\"cloudflare\"}" | j "d['result']['id']")
  echo "created tunnel $TUNNEL_NAME $TID"
else
  echo "reusing tunnel $TUNNEL_NAME $TID"
fi

# 2. Ingress: hostname -> basalt on localhost:8080 inside the Colab VM. Long timeouts for slow generations.
api -X PUT "$CF/accounts/$ACCOUNT_ID/cfd_tunnel/$TID/configurations" -d @- >/dev/null <<EOF
{"config":{"ingress":[
  {"hostname":"$PUBLIC_HOST","service":"http://127.0.0.1:$SERVE_PORT",
   "originRequest":{"connectTimeout":30,"keepAliveTimeout":120,"disableChunkedEncoding":false}},
  {"service":"http_status:404"}]}}
EOF
echo "ingress: https://$PUBLIC_HOST -> http://127.0.0.1:$SERVE_PORT"

# 3. DNS: proxied CNAME qwen4 -> <tunnel>.cfargotunnel.com. Wrangler's OAuth token has no DNS scope,
#    so try the API, then cloudflared (needs `cloudflared tunnel login` once), else print the manual step.
ZID=$(api "$CF/zones?name=$ZONE_NAME" | j "d['result'][0]['id']")
BODY="{\"type\":\"CNAME\",\"name\":\"$PUBLIC_HOST\",\"content\":\"$TID.cfargotunnel.com\",\"proxied\":true,\"comment\":\"qwen4 Colab G4 tunnel\"}"
if RES=$(api "$CF/zones/$ZID/dns_records?name=$PUBLIC_HOST" 2>/dev/null); then
  RID=$(echo "$RES" | j "d['result'][0]['id'] if d['result'] else ''")
  if [[ -z "$RID" ]]; then api -X POST "$CF/zones/$ZID/dns_records" -d "$BODY" >/dev/null; echo "created DNS $PUBLIC_HOST"
  else api -X PUT "$CF/zones/$ZID/dns_records/$RID" -d "$BODY" >/dev/null; echo "updated DNS $PUBLIC_HOST"; fi
elif [[ -f "$HOME/.cloudflared/cert.pem" ]]; then
  cloudflared tunnel route dns --overwrite-dns "$TID" "$PUBLIC_HOST"
else
  echo "!! DNS not created (token lacks DNS permission). Do ONE of:"
  echo "   a) cloudflared tunnel login   (pick $ZONE_NAME), then re-run ./tunnel-setup.sh"
  echo "   b) Cloudflare dashboard > $ZONE_NAME > DNS > add CNAME  ${PUBLIC_HOST%%.*} -> $TID.cfargotunnel.com  (Proxied)"
fi

# 4. Connector token (what cloudflared runs with inside Colab)
api "$CF/accounts/$ACCOUNT_ID/cfd_tunnel/$TID/token" | j "d['result']" > "$SECRETS/tunnel.token"
chmod 600 "$SECRETS/tunnel.token"; echo "saved $SECRETS/tunnel.token"

# 5. API key the server requires (Authorization: Bearer ...). Keep an existing one.
if [[ ! -s "$SECRETS/api.key" ]]; then
  echo "sk-qwen4-$(openssl rand -hex 24)" > "$SECRETS/api.key"; chmod 600 "$SECRETS/api.key"; echo "generated $SECRETS/api.key"
else echo "kept existing $SECRETS/api.key"; fi
