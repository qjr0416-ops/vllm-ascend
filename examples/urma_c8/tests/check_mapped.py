"""Check publication including zero misses, unused rows and replay."""
import ctypes as C
from pathlib import Path
import torch
import torch_npu

torch.npu.set_device(0)
lib=C.CDLL(str(Path(__file__).resolve().parents[1]/"native/liburma_scatter.so"))
P=C.c_void_p
lib.host_register_mapped.argtypes=[P,C.c_size_t,C.POINTER(P)]
lib.host_unregister_mapped.argtypes=[P]
lib.launch_publish_miss.argtypes=[P]*5+[C.c_uint32]*3
lib.launch_publish_miss.restype=None
lib.launch_signal_plan_ready.argtypes=[P,P]
lib.launch_signal_plan_ready.restype=None
cap,width=8,8192
span=cap*width
buffer=torch.full((2*span+cap,),-17,dtype=torch.int32)
signal=torch.zeros(8,dtype=torch.int64)
addr,flag=P(),P()
for arr,target in [(buffer,addr),(signal,flag)]:
    assert lib.host_register_mapped(arr.data_ptr(),arr.numel()*arr.element_size(),C.byref(target))==0
try:
    stream=torch.npu.current_stream().npu_stream
    for step,counts in enumerate(([0,1,31,32,33,111,4567,8192],[0,47,81],[0]),1):
        buffer.fill_(-17)
        src=torch.arange(len(counts)*width,dtype=torch.int32).reshape(-1,width)+step
        dst=src+99
        tensors=[x.npu() for x in (src,dst,torch.tensor(counts,dtype=torch.int32))]
        lib.launch_publish_miss(stream,*(t.data_ptr() for t in tensors),addr,len(counts),cap,width)
        lib.launch_signal_plan_ready(stream,flag)
        torch.npu.synchronize()
        assert signal[0].item()==step
        assert buffer[2*span:].tolist()==list(counts)+[0]*(cap-len(counts))
        for offset,ref in [(0,src),(span,dst)]:
            for i,n in enumerate(counts):
                row=buffer[offset+i*width:offset+(i+1)*width]
                assert torch.equal(row[:n],ref[i,:n]) and (row[n:]==-17).all()
        print("MAPPED_OK",counts)
finally:
    for arr in [buffer,signal]:
        lib.host_unregister_mapped(arr.data_ptr())
