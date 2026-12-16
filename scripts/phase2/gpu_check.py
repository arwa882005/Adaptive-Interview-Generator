"""Phase 2: minimal CUDA + bitsandbytes check (creates a context, quantizes one matrix)."""
import torch

print("torch", torch.__version__, "| cuda runtime", torch.version.cuda, "| available", torch.cuda.is_available())
x = torch.ones(4, device="cuda")
print("CUDA context OK on", torch.cuda.get_device_name(0), "| sum", x.sum().item())
print("capability", torch.cuda.get_device_capability(0), "| bf16 supported", torch.cuda.is_bf16_supported())
import bitsandbytes as bnb

a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
q, s = bnb.functional.quantize_4bit(a, quant_type="nf4")
print("bitsandbytes", bnb.__version__, "NF4 round-trip max err", float((a - bnb.functional.dequantize_4bit(q, s)).abs().max()))
free, total = torch.cuda.mem_get_info()
print(f"free {free/1024**3:.2f} GB of {total/1024**3:.2f} GB")
