#!/bin/bash
# Supply the csrc directory of the vllm-ascend v0.34.0rc1 source used for the runtime.
set -eo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:?pass vllm-ascend v0.34.0rc1 csrc path}"
test -d "$src/attention/kv_quant_sparse_flash_attention_vllm"
work=$(mktemp -d "$root/qsfa-build.XXXXXX")
tar -C "$src" --exclude=./build --exclude=./build_out --exclude=./output -cf - . | tar -C "$work" -xf -
cd "$work"
bash build.sh --pkg --ops=kv_quant_sparse_flash_attention_vllm --soc=ascend950 --vendor_name=qsfa034 -j12
mkdir -p "$root/qsfa"
bash build_out/cann-ops-transformer-qsfa034_linux-aarch64.run --quiet --install-path="$root/qsfa"
nm -D "$root/qsfa/vendors/qsfa034_transformer/op_api/lib/libcust_opapi.so" | grep aclnnKvQuantSparseFlashAttentionVllm
