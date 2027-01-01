"""Build-time validation for the dev image; runs no GPU computation."""
import math
import os
from pathlib import Path
import tempfile

import accelerate
import datasets
import numpy
import safetensors
import torch
import transformers
import triton
from torch.utils.cpp_extension import load

expected = os.environ.get("EXPECTED_CUDA", "12.8")
assert torch.version.cuda == expected, (torch.__version__, torch.version.cuda, expected)
print("torch", torch.__version__, "CUDA", torch.version.cuda, "triton", triton.__version__)
print("transformers", transformers.__version__, "accelerate", accelerate.__version__,
      "datasets", datasets.__version__, "numpy", numpy.__version__,
      "safetensors", safetensors.__version__)
x = torch.tensor([1.0, 2.0], device="cpu", requires_grad=True)
(x.square().sum()).backward()
torch.testing.assert_close(x.grad, torch.tensor([2.0, 4.0]))

# Compile the actual course CPU/CUDA custom operator for a GPU target without
# attempting to execute CUDA kernels or calling CUDA's device discovery.
lesson = Path("/course/lessons/11-pytorch")
with tempfile.TemporaryDirectory(prefix="cuda-train-extension-") as build:
    load(
        name="cuda_train_build_smoke",
        sources=[str(lesson / "operator.cpp"), str(lesson / "operator_cuda.cu")],
        build_directory=build,
        is_python_module=False,
        extra_cuda_cflags=["-O2"],
        verbose=True,
    )
    u = torch.tensor([-1.0, 0.0, 1.0], device="cpu")
    torch.testing.assert_close(
        torch.ops.cuda_train.scaled_relu(u, 1.5, -0.75),
        torch.relu(u * 1.5 - 0.75),
    )
assert math.isfinite(float(x.grad.sum()))
print("LLM image CPU import, autograd, compiled extension/CPU dispatch PASS; GPU runtime NOT tested")
