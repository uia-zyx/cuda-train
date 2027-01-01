#!/usr/bin/env bash
# Install only development packages used by the course, not a Linux GPU driver.
set -euo pipefail
mode="${1:?cuda or llm}"
minor="${2:?CUDA major.minor}"
nsight="${3:?0 or 1}"
[[ "$mode" == cuda || "$mode" == llm ]]
[[ "$minor" =~ ^[0-9]+\.[0-9]+$ ]]
[[ "$nsight" == 0 || "$nsight" == 1 ]]
suffix="${minor/./-}"
packages=(
  ca-certificates curl git build-essential cmake ninja-build
  python3 python3-dev python3-venv python3-pip pkg-config gdb procps time
  "cuda-nvcc-$suffix" "cuda-cudart-dev-$suffix"
  "cuda-cuobjdump-$suffix" "cuda-nvdisasm-$suffix"
  "cuda-sanitizer-$suffix" "cuda-nvtx-$suffix"
)
if [[ "$mode" == cuda ]]; then
  # The C++ GEMM labs link -lcublas and use its headers.
  packages+=("libcublas-dev-$suffix")
fi
if [[ "$nsight" == 1 ]]; then
  packages+=("cuda-nsight-systems-$suffix" "cuda-nsight-compute-$suffix")
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends "${packages[@]}"
rm -rf /var/lib/apt/lists/*
# Some Toolkit releases install the profiling CLI in /opt/nvidia.
# Provide the command on PATH without overriding an existing binary.
ensure_cli() {
  local name="$1" path
  if command -v "$name" >/dev/null 2>&1; then return; fi
  path="$(find "/usr/local/cuda-$minor" /opt/nvidia -type f -name "$name" -perm /111 2>/dev/null | sort | head -n 1 || true)"
  if [[ -z "$path" ]]; then printf 'Missing %s after installation\n' "$name" >&2; exit 1; fi
  ln -s "$path" "/usr/local/bin/$name"
}
ensure_cli compute-sanitizer
if [[ "$nsight" == 1 ]]; then
  ensure_cli nsys
  ensure_cli ncu
fi
nvcc --version
nvcc --version | grep -F "release $minor,"
compute-sanitizer --version
if [[ "$nsight" == 1 ]]; then
  nsys --version
  ncu --version
fi
# Editable checkout support: no host-root writes when UID/GID are matched.
if ! getent group 1000 >/dev/null; then groupadd -g 1000 student; fi
if ! getent passwd 1000 >/dev/null; then
  useradd -m -u 1000 -g 1000 -s /bin/bash student
fi
