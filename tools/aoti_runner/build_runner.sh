#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

cfg=$("${PYTHON:-python}" - <<'PY'
from pathlib import Path
import torch
from torch.utils.cpp_extension import include_paths

root = Path(torch.__file__).resolve().parent
print(root / "lib")
# CUDAGuard의 인라인 함수가 cudart를 직접 호출한다. torch가 로드한 버전을 그대로 링크한다.
runtime = next((line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                if "/libcudart.so" in line), "")
print(runtime)
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
for path in include_paths():
    print(path)
if torch.version.cuda:
    # pip cu12/cu13 휠 또는 시스템 CUDA Toolkit
    if not runtime:
        raise RuntimeError("torch CUDA 런타임 경로를 찾을 수 없습니다")
    from torch.utils.cpp_extension import CUDA_HOME
    dirs = list((root.parent / "nvidia").glob("*/include"))
    if (root.parent / "triton" / "backends" / "nvidia" / "include").is_dir():
        dirs.append(root.parent / "triton" / "backends" / "nvidia" / "include")
    if CUDA_HOME:
        dirs.append(Path(CUDA_HOME) / "include")
    for path in dirs:
        print(path)
        if (path / "cccl").is_dir():
            print(path / "cccl")
PY
)
mapfile -t paths <<< "$cfg"
lib=${paths[0]}
runtime=${paths[1]}
flags=("-D_GLIBCXX_USE_CXX11_ABI=${paths[2]}")
for inc in "${paths[@]:3}"; do flags+=("-I$inc"); done
libs=(-ltorch -ltorch_cpu -lc10)
if [[ -f $lib/libtorch_cuda.so ]]; then
    flags+=(-DSTS2_CUDA)
    libs+=(-ltorch_cuda -lc10_cuda "$runtime" "-Wl,-rpath,${runtime%/*}")
fi
exec "${CXX:-c++}" -std=c++20 -O3 -fPIC -shared "${flags[@]}" sts2_aoti_runner.cpp \
    -L"$lib" "-Wl,-rpath,$lib" -Wl,-z,defs,--no-as-needed "${libs[@]}" -o libsts2_aoti.so
