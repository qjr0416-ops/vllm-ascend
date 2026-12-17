# Echo source provenance

`vendor/echo` is the unmodified buildable road2 source snapshot. It contains the upstream CMake project, build script and both C++ source directories needed for its Torch library. The original copyright and license headers are retained. No machine-built shared library is tracked here.

| Origin | Pinned revision |
|---|---|
| [Echo upstream](https://gitcode.com/pengshihao/kvoffload_simt_echo) | `0616d7ed2259f5cf81ae9cd15bfc391e68f45ed4` |
| [Measured snapshot in kv-union-test](https://gitcode.com/pengshihao/kv-union-test/tree/26f3d17329193fc5db9c7103a913270398eff53c/operators/road2) | `26f3d17329193fc5db9c7103a913270398eff53c:operators/road2` |
| Git tree of the whole snapshot | `748be6536b7cd48f05d746d36e084e3a612a7708` |
| Git tree of the upstream csrc directory | `ff44f61ce4b75aad612d7afee756089b48fae07a` |

Run `git rev-parse HEAD:vendor/echo` to compare the checked-in tree. Update the source, these revisions and device regression results together when upgrading. The initialization and workspace sizes in `echo_plan.py` correspond to the compact HTD allocation in the pinned kv-union-test reference. MemFabric Hybrid, CANN, vLLM and vLLM-Ascend are installed in the receiving image.

The optional tiled bookkeeping experiment applies `integration/patches/echo-tiled-bookkeeping.patch` to the road2 snapshot during a separate build. Its prepare stage retains the upstream request-by-token partition.
