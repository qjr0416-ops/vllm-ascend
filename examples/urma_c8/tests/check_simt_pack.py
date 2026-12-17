"""Run under a one-card lease after building liburma_scatter.so."""
import os
import torch
import torch_npu
from integration.ascend034_slots import LayerRows

torch.npu.set_device(0)
torch.manual_seed(42)
for batch in (1, 2, 4, 8):
    os.environ["KV_PACK"] = "simt"
    layer = LayerRows(batch, 128, batch * 4, "npu")
    hot = torch.randn((9, 130, 576), dtype=torch.bfloat16)[:, :128]
    layer.k.normal_()
    layer.v.normal_()
    direct = torch.cat([layer.k.cpu(), layer.v.cpu()], dim=1)
    data = torch.cat([hot.reshape(-1, 576), direct])
    rows = torch.randint(-1, len(data)+1, (batch*4, 2048), dtype=torch.int32)
    rows[0, :10] = torch.tensor([-1, 0, 127, 128, 1151, 1152, 1152, 1152+layer.bank, len(data)-1, len(data)])
    rows[-1].fill_(-1)
    expected = data[rows.long().clamp(0, len(data)-1)]
    expected[(rows < 0) | (rows >= len(data))] = 0
    dev = torch.empty((9,130,576), device="npu", dtype=torch.bfloat16)[:, :128]
    dev.copy_(hot.contiguous().npu())
    indices = rows.npu()
    k = torch.empty((*rows.shape,512), device="npu", dtype=torch.bfloat16)
    v = torch.empty((*rows.shape,64), device="npu", dtype=torch.bfloat16)
    for mode in ("simt", "triton"):
        if mode == "triton":
            layer.simt = None
        k.fill_(99)
        v.fill_(99)
        layer.pack(dev, indices, k, v, 512)
        got = torch.cat([k.cpu(), v.cpu()], dim=2)
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16)), (batch,mode)
        print("BITWISE_OK",batch,mode,flush=True)
