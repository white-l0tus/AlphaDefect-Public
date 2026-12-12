"""PyTorch 없이 공유 라이브러리를 로드하고 내보낸 첫 버킷의 eager 기준값과 비교한다."""
import argparse
import ctypes as c
import json
from pathlib import Path

import numpy as np


class Desc(c.Structure):
    _fields_ = [("data", c.c_void_p), ("dtype", c.c_int32), ("ndim", c.c_int32), ("shape", c.POINTER(c.c_int64))]


DTYPES = dict(f32=np.float32, i64=np.int64, i32=np.int32, bool=np.bool_, bf16=np.uint16)


def descriptors(xs):
    return (Desc * len(xs))(*(Desc(x.ctypes.data, list(DTYPES.values()).index(x.dtype), x.ndim,
                                   x.ctypes.shape_as(c.c_int64)) for x in xs))


def run(model, fixture, library, device, atol):
    f = json.loads((fixture / "fixture.json").read_text())
    lib = c.CDLL(str(library.resolve()))
    error = c.create_string_buffer(4096)
    lib.sts2_aoti_load.argtypes = [c.c_char_p, c.c_int32, c.c_char_p, c.c_size_t]
    lib.sts2_aoti_load.restype = c.c_void_p
    lib.sts2_aoti_run.argtypes = [c.c_void_p, c.POINTER(Desc), c.c_int32, c.POINTER(Desc), c.c_int32,
                                  c.c_char_p, c.c_size_t]
    lib.sts2_aoti_run.restype = c.c_int32
    lib.sts2_aoti_free.argtypes = [c.c_void_p]
    lib.sts2_aoti_free.restype = None

    def read(group):
        return [np.fromfile(fixture / x["file"], DTYPES[x["dtype"]]).reshape(x["shape"]) for x in f[group].values()]

    xs, expected = read("inputs"), read("outputs")
    ys = [np.empty_like(x) for x in expected]
    ins, outs = descriptors(xs), descriptors(ys)
    handle = lib.sts2_aoti_load(bytes(model), device, error, len(error))
    if not handle:
        raise RuntimeError(error.value)

    def invoke():
        return lib.sts2_aoti_run(handle, ins, len(ins), outs, len(outs), error, len(error))

    try:
        ins[0].ndim += 1
        if invoke() == 0 or not error.value:
            raise RuntimeError("입력 차원 오류가 보고되지 않았습니다")
        ins[0].ndim -= 1
        for iteration in range(2):
            for y in ys:
                y.fill(np.nan)
            if invoke() != 0:
                raise RuntimeError(error.value)
            for k, y, x in zip(f["outputs"], ys, expected):
                np.testing.assert_allclose(y, x, rtol=0, atol=atol, equal_nan=False)
                if iteration:
                    valid = np.isfinite(x)
                    print(k, "max_abs_diff", np.abs(y[valid] - x[valid]).max(initial=0))
    finally:
        lib.sts2_aoti_free(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--library", type=Path, default=Path(__file__).with_name("libsts2_aoti.so"))
    parser.add_argument("--device-index", type=int, default=-1)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    run(args.model, args.fixture, args.library, args.device_index, args.atol)
