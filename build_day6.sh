#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
CXX="${CXX:-g++}"
OUT_CPU="${OUT_CPU:-$DIR/day6_gdn_2pc_cpu}"
OUT_GPU="${OUT_GPU:-$DIR/day6_gdn_2pc_gpu}"
CUDA_ARCH="${CUDA_ARCH:-compute_86}"
MODE="${1:-auto}"

COMMON_FLAGS=(-O3 -std=c++17 -Wall -Wextra -Werror)
if [[ "$(uname -s)" == "Linux" ]]; then
  COMMON_FLAGS+=(-march=native -fopenmp -pthread)
elif [[ "$(uname -s)" == "Darwin" ]]; then
  COMMON_FLAGS+=(-mcpu=native -pthread)
fi

build_cpu() {
  echo "[build_day6] Building CPU binary -> $OUT_CPU"
  "$CXX" "${COMMON_FLAGS[@]}" "$DIR/day6_gdn_2pc_opt.cpp" -o "$OUT_CPU"
}

build_gpu() {
  local nvcc_bin="${NVCC:-$(command -v nvcc || true)}"
  if [[ -z "$nvcc_bin" ]]; then
    echo "[build_day6] ERROR: nvcc not found; cannot build GPU binary." >&2
    exit 1
  fi
  echo "[build_day6] Building CUDA object ($nvcc_bin, -arch=$CUDA_ARCH)"
  "$nvcc_bin" -O3 -std=c++17 -arch="$CUDA_ARCH" -Xcompiler -fPIC \
    -c "$DIR/day6_gpu_backend.cu" -o "$DIR/day6_gpu_backend.o"

  local cuda_lib_flags=()
  for d in /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu /usr/lib64; do
    if [[ -e "$d/libcudart.so" || -e "$d/libcudart_static.a" ]]; then
      cuda_lib_flags+=(-L"$d")
    fi
  done
  echo "[build_day6] Building GPU binary -> $OUT_GPU"
  "$CXX" "${COMMON_FLAGS[@]}" -DUSE_CUDA \
    "$DIR/day6_gdn_2pc_opt.cpp" "$DIR/day6_gpu_backend.o" \
    "${cuda_lib_flags[@]}" -lcudart -o "$OUT_GPU"
}

case "$MODE" in
  cpu)
    build_cpu
    ;;
  gpu)
    build_gpu
    ;;
  all)
    build_cpu
    build_gpu
    ;;
  auto)
    build_cpu
    if command -v nvcc >/dev/null 2>&1; then
      build_gpu
    else
      echo "[build_day6] nvcc not found; built CPU binary only."
    fi
    ;;
  *)
    echo "Usage: $0 [auto|cpu|gpu|all]" >&2
    exit 1
    ;;
esac
echo "[build_day6] Done."
