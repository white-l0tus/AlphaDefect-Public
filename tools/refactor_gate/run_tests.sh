#!/usr/bin/env bash
set -euo pipefail

path=tests
workers=6
dist=(--dist=worksteal)
markers='not slow and not perf and not experimental'
case "${1:-}" in
    unit) path=tests/unit; workers=4; dist=(); markers='not slow' ;;
    integration) path=tests/integration ;;
    core) ;;
    f7) markers='not slow' ;;
    experimental) markers='experimental or perf' ;;
    *) echo "Usage: $0 {unit|integration|core|f7|experimental}" >&2; exit 2 ;;
esac
shift

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 RAYON_NUM_THREADS=1
export STS2_BIN_DIR="${STS2_BIN_DIR:-/home/bluearan/sts2/spire-mentor/sts2-rs/target/release}"
export STS2_RUST_BIN="${STS2_RUST_BIN:-$STS2_BIN_DIR/fool-envd}"
cd "$(dirname "${BASH_SOURCE[0]}")/../../python"
exec nice -n 10 ionice -c 2 -n 7 "${PY:-python3}" -m pytest "$path" -n "$workers" "${dist[@]}" -m "$markers" "$@"
