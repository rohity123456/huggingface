import torch, platform, sys
print("Python:", sys.version.split()[0])
print("macOS:", platform.mac_ver()[0])
print("PyTorch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
print("MPS built:", torch.backends.mps.is_built())
if torch.backends.mps.is_available():
    x = torch.randn(2048, 2048, device="mps")
    y = torch.mm(x, x)
    print("MPS matmul ok:", y.mean().item())
else:
    print("Run on CPU fallback test...")
    x = torch.randn(2048, 2048)
    y = torch.mm(x, x)
    print("CPU matmul ok:", y.mean().item())
