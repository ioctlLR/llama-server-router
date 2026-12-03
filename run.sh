#!/bin/bash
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
# Console and log file, children's output included. Not a pipeline: python stays this
# PID for a supervisor's signals. tee ignores the job's signals (-i: bash's trap '' INT
# does not survive its exec) and leaves at EOF, once the router and its children have
# exited, so the shutdown's lines reach the log.
ROUTER_LOG="${ROUTER_LOG-$PWD/router.log}"
if [ -n "$ROUTER_LOG" ]; then
    exec > >(trap '' TERM HUP; exec tee -i -a "$ROUTER_LOG") 2>&1
fi
exec .venv/bin/python src/main.py
