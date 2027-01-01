"""Expose missing CUDA library headers from the *installed* PyTorch CUDA wheels.

The CUDA toolkit owns core headers. Never overwrite them and never fetch code.
ATen/cuda/CUDAContext.h includes cuBLAS/cuSPARSE/cuSOLVER declarations.
For this dev image they live in nvidia/*/include inside the venv rather than
a second, duplicate installation of the same (large) CUDA library packages.
"""
import os
import site
from pathlib import Path

target = Path(os.environ["CUDA_HOME"]) / "include"
assert target.is_dir(), target
roots = [Path(p) / "nvidia" for p in site.getsitepackages()]
added = 0
# Link only the library header trees needed by the C++/CUDA extension API.
for component in ("cublas", "cusparse", "cusolver", "nvjitlink", "cuda_nvrtc"):
    for root in roots:
        source = root / component / "include"
        if not source.is_dir():
            continue
        for item in sorted(source.iterdir()):
            out = target / item.name
            if not out.exists() and not out.is_symlink():
                out.symlink_to(item.resolve(), target_is_directory=item.is_dir())
                added += 1
# Fail the image build instead of pretending that extension development works.
for name in ("cublas_v2.h", "cublasLt.h", "cusparse.h", "cusolverDn.h"):
    assert (target / name).is_file(), f"Required CUDA header unavailable: {name}"
print(f"CUDA wheel header bridge: {added} missing entries linked; Toolkit headers preserved")
