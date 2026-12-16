"""Phase 2: talk to the NVIDIA driver directly (no PyTorch) to locate a CUDA failure."""
import ctypes

cuda = ctypes.WinDLL("nvcuda.dll")
names = {0: "CUDA_SUCCESS", 46: "CUDA_ERROR_DEVICES_UNAVAILABLE (device busy/unavailable)",
         100: "CUDA_ERROR_NO_DEVICE", 999: "CUDA_ERROR_UNKNOWN", 3: "CUDA_ERROR_NOT_INITIALIZED",
         35: "CUDA_ERROR_INSUFFICIENT_DRIVER"}


def chk(label, rc):
    print(f"{label:<22} -> {rc} {names.get(rc, '')}")
    return rc


ver = ctypes.c_int()
chk("cuDriverGetVersion", cuda.cuDriverGetVersion(ctypes.byref(ver)))
print("driver supports CUDA", ver.value // 1000, ".", (ver.value % 1000) // 10)
if chk("cuInit", cuda.cuInit(0)) == 0:
    dev = ctypes.c_int()
    chk("cuDeviceGet", cuda.cuDeviceGet(ctypes.byref(dev), 0))
    ctx = ctypes.c_void_p()
    if chk("cuDevicePrimaryCtxRetain", cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)) == 0:
        cuda.cuDevicePrimaryCtxRelease(dev)
        print("Driver-level CUDA context works.")
