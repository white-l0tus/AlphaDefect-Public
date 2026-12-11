#!/usr/bin/env python3
"""골든 테이프 C# `cs_hash` 사슬 재생 (Direct Frame Bridge 설계서 7절 G2: W2-1 직후 게이트).

헤드리스 엔진(`Sts2Headless.dll serve`)을 골든 레코드의 reset 그대로 시작하고, `tape`(C# 행동 인덱스)대로 진행하며
스텝마다 공개 프레임 해시(sts2-research `experiments/parity/golden_replay.py` 의 `pub_hash` 와 같은 정의)가
기록된 `cs_hash[t]` 와 같은지 본다. `DecisionRules` 추출처럼 "동작 불변"이어야 하는 엔진 변경의 회귀 게이트다.

표준 라이브러리만 쓴다(numpy·torch 불필요).

  python3 -I golden_cs_hash.py --dll .../Sts2Headless.dll GOLDEN.jsonl [--jobs 5] [--dotnet ~/.dotnet9/dotnet]

종료 코드: 전부 일치 0, 하나라도 다르면 1.
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def pub_hash(raw: bytes) -> str:
    """golden_replay.py 의 pub_hash 와 같다(헤더 12·14 를 0 으로, 라벨 제외, 토큰 정수·특징 + 후보 정수·특징)."""
    if len(raw) < 136 or struct.unpack_from("<i", raw)[0] != 27:
        raise ValueError("형식 27 프레임이 필요합니다")
    n, m = struct.unpack_from("<ii", raw, 8)
    if min(n, m) < 0 or 136 + 116 * n + 76 * m > len(raw):
        raise ValueError("프레임의 토큰·후보 길이가 잘못되었습니다")
    head = bytearray(raw[:136])
    head[48:52] = b"\0\0\0\0"
    head[56:60] = b"\0\0\0\0"
    o_tf = 136 + n * 20
    o_tp = o_tf + n * 88
    o_ci = o_tp + n * 8
    o_cf = o_ci + m * 20
    h = hashlib.blake2b(digest_size=8)
    h.update(bytes(head))
    h.update(raw[136:o_tp])
    h.update(raw[o_ci : o_cf + m * 56])
    return h.hexdigest()


class Engine:
    def __init__(self, dotnet, dll):
        env = dict(os.environ)
        env.setdefault("DOTNET_ROOT", os.path.dirname(dotnet))
        self.p = subprocess.Popen(
            [dotnet, dll, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, bufsize=0
        )

    def req(self, d):
        self.p.stdin.write((json.dumps(d, ensure_ascii=False) + "\n").encode("utf-8"))
        self.p.stdin.flush()
        (n,) = struct.unpack("<i", self._read(4))
        body = self._read(n)
        if n >= 4 and struct.unpack_from("<i", body)[0] == -1:
            raise RuntimeError(body[4:].decode("utf-8", "replace"))
        return body

    def _read(self, n):
        out = b""
        while len(out) < n:
            c = self.p.stdout.read(n - len(out))
            if not c:
                raise RuntimeError(f"engine exited ({self.p.poll()})")
            out += c
        return out

    def close(self):
        try:
            self.p.stdin.write(b'{"op":"close"}\n')
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def replay(g, dotnet, dll):
    t0 = time.time()
    eng = Engine(dotnet, dll)
    first = None
    try:
        raw = eng.req(g["reset"])
        for t, want in enumerate(g["cs_hash"]):
            got = pub_hash(raw)
            if got != want and first is None:
                first = dict(step=t, want=want, got=got)
                break
            if t < len(g["tape"]):
                raw = eng.req({"op": "step", "action": int(g["tape"][t])})
    except Exception as e:  # noqa: BLE001
        first = first or dict(step=-1, error=str(e))
    finally:
        eng.close()
    return dict(id=g["id"], frames=len(g["cs_hash"]), first_diff=first, sec=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden", nargs="+")
    ap.add_argument("--dll", required=True)
    ap.add_argument("--dotnet", default=os.path.expanduser("~/.dotnet9/dotnet"))
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    recs = [json.loads(l) for p in a.golden for l in open(p, encoding="utf-8") if l.strip()]
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda g: replay(g, a.dotnet, a.dll), recs))
    total = sum(r["frames"] for r in res)
    bad = [r for r in res if r["first_diff"]]
    for r in res:
        print(json.dumps(r, ensure_ascii=False))
    ok = total - sum(r["frames"] for r in bad)
    print(f"[golden] 런 {len(res)}, 프레임 {total}, 사슬 일치 런 {len(res) - len(bad)}/{len(res)}, 일치 프레임(불일치 런 제외) {ok}/{total}, {time.time() - t0:.1f}s")
    print("[golden] 통과" if not bad else "[golden] 실패")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
