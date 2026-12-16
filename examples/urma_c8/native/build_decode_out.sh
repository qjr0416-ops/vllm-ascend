#!/usr/bin/env bash
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export BF_DISPATCH_SOURCE="$root/native/decode_kv_out.cpp"
out="$root/.local/plan-load"
mkdir -p "$out"
export BF_DISPATCH_OUTPUT="$out/libkv_decode_out.so"
exec bash "$root/experiments/bf16-ordered-indexer/build_dispatch.sh"
