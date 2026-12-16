#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
cmake -S urma_scatter_src -B build-urma034 -DSOC_VERSION=Ascend950DT -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build-urma034 -j4
cp build-urma034/liburma_scatter.so .
g++ -O3 -std=c++17 -shared -fPIC -pthread tail_prefetch_034.cpp -I"$ASCEND_HOME_PATH/include" -L/usr/local/Ascend/driver/lib64/driver -lascend_hal -o libtail_prefetch_034.so
