#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
CXX="${CXX:-g++}"
CUDA_ARCH="${CUDA_ARCH:-compute_86}"
MODE="${1:-cpu}"

COMMON_FLAGS=(-O3 -std=c++17 -Wall -Wextra -Werror)
if [[ "$(uname -s)" == "Linux" ]]; then
  COMMON_FLAGS+=(-march=native -fopenmp -pthread)
elif [[ "$(uname -s)" == "Darwin" ]]; then
  COMMON_FLAGS+=(-mcpu=native -pthread)
fi

build_cpu() {
  echo "[build_all] Building day6_gdn_2pc_cpu"
  "$CXX" "${COMMON_FLAGS[@]}" "$DIR/day6_gdn_2pc_opt.cpp" -o "$DIR/day6_gdn_2pc_cpu"
  echo "[build_all] Building day6_e2e_2pc_cpu"
  "$CXX" "${COMMON_FLAGS[@]}" "$DIR/day6_e2e_2pc.cpp" -o "$DIR/day6_e2e_2pc_cpu"
}

build_gpu() {
  local nvcc_bin="${NVCC:-$(command -v nvcc || true)}"
  if [[ -z "$nvcc_bin" ]]; then
    echo "[build_all] ERROR: nvcc not found." >&2
    exit 1
  fi
  echo "[build_all] Building CUDA backend object (-arch=$CUDA_ARCH)"
  "$nvcc_bin" -O3 -std=c++17 -arch="$CUDA_ARCH" -Xcompiler -fPIC \
    -c "$DIR/day6_gpu_backend.cu" -o "$DIR/day6_gpu_backend.o"
  local cuda_lib_flags=()
  for d in /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu /usr/lib64; do
    if [[ -e "$d/libcudart.so" || -e "$d/libcudart_static.a" ]]; then
      cuda_lib_flags+=(-L"$d")
    fi
  done
  echo "[build_all] Building day6_gdn_2pc_gpu"
  "$CXX" "${COMMON_FLAGS[@]}" -DUSE_CUDA \
    "$DIR/day6_gdn_2pc_opt.cpp" "$DIR/day6_gpu_backend.o" \
    "${cuda_lib_flags[@]}" -lcudart -o "$DIR/day6_gdn_2pc_gpu"
  echo "[build_all] Building day6_e2e_2pc_gpu"
  "$CXX" "${COMMON_FLAGS[@]}" -DUSE_CUDA \
    "$DIR/day6_e2e_2pc.cpp" "$DIR/day6_gpu_backend.o" \
    "${cuda_lib_flags[@]}" -lcudart -o "$DIR/day6_e2e_2pc_gpu"
}

case "$MODE" in
  cpu) build_cpu ;;
  gpu) build_gpu ;;
  all) build_cpu; build_gpu ;;
  *) echo "Usage: $0 [cpu|gpu|all]" >&2; exit 1 ;;
esac
echo "[build_all] Done."
