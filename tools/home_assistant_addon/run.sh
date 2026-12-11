#!/usr/bin/with-contenv bashio
set -euo pipefail

# Supervisor omits retired schema keys from /data/options.json.
options="$(bashio::app.options)"
/opt/venv/bin/python3 /map_settings.py <<< "$options"
if jq -e 'has("protocol") or has("targets")' >/dev/null <<< "$options"; then
    bashio::app.options self "$(jq -c 'del(.protocol, .targets)' <<< "$options")"
fi

ESPECTRE_INGRESS_PORT="$(bashio::app.ingress_port)"
export ESPECTRE_INGRESS_PORT
exec /opt/venv/bin/python3 -u /panel.py
