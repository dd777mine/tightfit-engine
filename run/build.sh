#!/bin/bash
# Build the engine inside the container. Nothing is installed on the host. usage: run/build.sh
set -e
R="$(cd "$(dirname "$0")/.." && pwd)"
command -v docker >/dev/null || { echo "docker is required"; exit 1; }
docker image inspect tightfit-engine >/dev/null 2>&1 || docker build -t tightfit-engine - < "$R/run/Dockerfile"
docker run --rm -v "$R:/w" -w /w -e RUSTFLAGS='-C target-cpu=znver2' tightfit-engine cargo build --release
