#!/bin/sh
# ROCR_VISIBLE_DEVICES (hides the iGPU from the ROCm build) comes from
# /etc/environment; a systemd unit needs EnvironmentFile=/etc/environment.
if [ -z "$ROCR_VISIBLE_DEVICES" ]; then
    echo "ROCR_VISIBLE_DEVICES is not set; refusing to start (ROCm build would see the iGPU)" >&2
    exit 1
fi

cd "$(dirname "$0")"
# router.toml, and one file per model in configs/models/ (MODELS_DIR's default:
# models/ beside router.toml). scripts/convert-config.py converts the old
# config.json + models.json + presets.ini.
export ROUTER_CONFIG_PATH="$PWD/configs/router.toml"
export MODELS_DIR="$PWD/configs/models"
export HISTORY_DB_PATH="$PWD/webui/history.db"
export ROUTER_HOST="${ROUTER_HOST:-127.0.0.1}"
exec .venv/bin/python src/main.py
