#!/bin/bash
# Start the server. usage: run/serve.sh [--check] [port]
#   --check   only check the machine and the files, do not start
# Environment: HOST=<LAN address> to listen there besides 127.0.0.1; MODEL=<directory>; any TIGHTFIT_* key.
R="$(cd "$(dirname "$0")/.." && pwd)"; cd "$R" || exit 1
CHECK=; [ "$1" = --check ] && { CHECK=1; shift; }
PORT=${1:-8090}; MODEL=${MODEL:-models/qwen4-gsq}; bad=0
fail() { echo "ERROR: $1" >&2; bad=1; }
warn() { echo "WARNING: $1" >&2; }

# Machine
command -v docker >/dev/null || fail "docker is not installed"
[ -e /dev/kfd ] || fail "/dev/kfd is missing: the amdgpu driver with compute (KFD) support is not loaded"
grep -qsE '^gfx_target_version 90012$' /sys/class/kfd/kfd/topology/nodes/*/properties || fail "no gfx90c GPU found: this engine supports only Vega (gfx90c) APUs such as the Ryzen 7 5700U"
ram=$(awk '/MemTotal/{print int($2 / 1048576)}' /proc/meminfo)
[ "$ram" -ge 36 ] || fail "$ram GiB of RAM: the tested configuration needs 40 GB (dual channel)"
gtt=$(cat /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null | head -1)
[ -z "$gtt" ] || [ "$gtt" -ge 18000000000 ] || fail "GPU memory limit (GTT) is $((gtt / 1000000000)) GB, about 19 GB is needed (kernel parameter amdgpu.gttsize)"
# Files
[ -x target/release/q4-server ] || fail "not built: run run/build.sh"
for f in "$MODEL"/*-00001-of-00002.gguf "$MODEL"/*-00002-of-00002.gguf "$MODEL/dflash2.safetensors"; do
  [ -f "$f" ] || fail "missing $f: run run/download.sh"
done
[ $bad = 0 ] || exit 1
[ -n "$CHECK" ] && { echo "All checks passed"; exit 0; }

# API keys: created on the first start, required for every request
[ -s api_keys ] || { umask 077; echo "main:sk-tf-$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')" > api_keys; echo "New API key written to $R/api_keys"; }

# Defaults tuned for speed with 40 GB. A value from the environment or from tightfit.conf wins
CONF=${TIGHTFIT_CONFIG:-tightfit.conf}
def() {
  [ -n "${!1}" ] && { export "$1"; return; }
  grep -qsE "^[[:space:]]*$1[[:space:]]*=" "$CONF" || export "$1=$2"
}
def TIGHTFIT_KEYS api_keys; def TIGHTFIT_K 4; def TIGHTFIT_KV_GB 6; def TIGHTFIT_CACHE 0.5; def TIGHTFIT_PARK_GB 1
def TIGHTFIT_IDLE_S 60; def TIGHTFIT_KEEP 1; def TIGHTFIT_CACHE_DIR cache; def TIGHTFIT_CACHE_DISK_GB 15
[ -n "$HOST" ] && export TIGHTFIT_HOST=$HOST
ENVS=(); for v in $(compgen -e | grep '^TIGHTFIT_'); do ENVS+=(-e "$v"); done

# Optional: with the kernel parameter numa=fake=8 the engine asks the host to move it between memory nodes
NAME=tightfit-engine-$$; HELPER=
if [ -d /sys/devices/system/node/node7 ]; then
  ( while sleep 0.1; do [ -f "$NAME.req" ] || continue; N=$(cat "$NAME.req"); rm -f "$NAME.req"
      case "$N" in 5-7|0-4) docker update --cpuset-mems "$N" $NAME >/dev/null && echo "$N" > "$NAME.ack" || echo no > "$NAME.ack";; esac
    done ) & HELPER=$!
  ENVS+=(-e "TIGHTFIT_MEMS=/w/$NAME")
fi
trap '[ -n "$HELPER" ] && kill $HELPER 2>/dev/null; docker rm -f $NAME >/dev/null 2>&1; rm -f "$NAME.req" "$NAME.ack" "$NAME.tmp"' EXIT
trap 'exit 130' INT TERM HUP
# Host network so that 127.0.0.1 is the real one. SYS_ADMIN and no seccomp: the engine reads physical page
# addresses (/proc/self/pagemap) and sets its NUMA policy to place weights in the faster memory
docker run --rm --init --name $NAME --network host --device=/dev/kfd --device=/dev/dri --group-add video \
  --cap-add SYS_ADMIN --security-opt seccomp=unconfined --ulimit memlock=-1 "${ENVS[@]}" -v "$R:/w" -w /w \
  tightfit-engine target/release/q4-server "$MODEL" "$PORT"
