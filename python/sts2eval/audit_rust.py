"""`V_pub` 가치 감사(설계서 5.3절, W3-3): `value_audit` 바이너리의 `RustEvalDriver` 어댑터와 감사 요약 `summarize_value_audit`.

`value_audit`(sts2-alphadefect 예제)은 그리디 런의 보스·엘리트 전투 결정을 `--stride`마다 골라, 사전확률 상위 `--cands`수를
재시드 월드 `--worlds`개(수끼리 같은 시드, 공통 난수)에서 둔다. 결정 한 줄: `v`, `greedy`, `prior`, 수×월드의 `q1`(한 수 뒤 가치),
`ql`(전투 마지막 결정 가치), `qr`(전투 종료 가치), `hp_end`, `died`. 런 한 줄(`"run": true`): 승패·층·`fights`(실제 궤적의 전투별
`v_last`·`v_post`). 런 줄은 그 런의 결정 줄 뒤에 한 번에 쓰이므로 바이너리는 출력 파일만 보고 재개한다.

요약 지표(값은 보상 단위, 기준은 `value_audit_results.md`의 `v36500` 감사):
- 1스텝 지터: 결정론적 그리디 수(모든 월드의 `q1`이 같다)에서 `abs(V − Q1)`. 같은 국면을 한 수 진행했을 뿐이라 0이어야 한다(기준 중앙값 0.030).
- 전투 종료 절벽: `V − QR[greedy]` 평균(기준 +0.34). 실제 궤적의 `v_last − v_post`도 함께 낸다.
- 승자의 저주: `V − max Q1`과 `V − Q1[greedy]`의 차. 최대를 고르면 흔들림 때문에 위로 치우치는 정도(기준 −0.038 대 +0.010).
- 경합 형제 동점률: 두 수 모두 사전확률 ≥ 0.05인 쌍 가운데 월드 평균 `q1`이 완전히 같은 비율과, 격차가 `near` 이하인 근접 쌍
  가운데 완전 동점 비율. `bf16` 함정이 생기면 0 근처에서 두 자릿수로 뛴다(설계서 G1-d: 1% 미만, 사고 당시 25–40%).
- `bf16` 격자 비율: 0이 아닌 `v`가 `bf16`으로 정확히 표현되는 비율. `fp32` 값이 우연히 그럴 확률은 `2^-16` 수준이라 약 0이어야 한다.

분석부는 torch 없이 돈다(포드 밖, 로컬 컨트롤 타워에서도 집계할 수 있게).
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as st
import struct
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

from sts2env.runtime import find_rust_bin

from .driver_rust import InferenceUnavailable, RustEvalDriver
from .hooks import Aggregator
from .report import Report, md_table
from .sink import SCHEMA

AUDIT = "value_audit"
FP32_STRICT = "fp32_strict"         # Precision.FP32_STRICT의 값(str Enum이라 그대로 비교된다). torch를 끌어오지 않는다
CONTESTED_PRIOR = 0.05              # value_audit.py의 경합 쌍 기준(두 수 모두 사전확률 ≥ 0.05)
NEAR = 0.008                        # 근접 형제: bf16 격자 간격([1, 2)에서 2^-7)
GRID_MIN_N = 32                     # policy.assert_not_bf16_grid와 같은 최소 표본


class ValueAuditPrecisionError(RuntimeError):
    """감사 입력이 bf16 격자 위에 있다(정밀도 규약 I-8 위반). `fp32_strict` 서버로 다시 수집한다."""


# ---------------------------------------------------------------- 드라이버 ----

def _seed_list(path: str | os.PathLike) -> list[str]:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("seeds"), list):
        raise ValueError("value_audit의 시드 파일은 {\"seeds\": [...]} 형식이어야 한다")
    return raw["seeds"]


class ValueAuditDriver(RustEvalDriver):
    """`value_audit` 청크 발사. 명령줄·추론 서버 수명은 `RustEvalDriver`와 같고, 감사 인자만 다르다(정밀도는 `fp32_strict` 고정)."""

    def __init__(self, *, model, socket_path, binary=None, worlds=16, cands=4, stride=30, cap=None, arm=AUDIT, spec=None,
                 worker=None):
        if worlds < 4 or cands < 2 or stride < 1 or (cap is not None and cap < 1):
            raise ValueError("worlds ≥ 4(월드 절반 비교), cands ≥ 2, stride ≥ 1, cap ≥ 1이어야 한다")
        self.binary = find_rust_bin(AUDIT, binary)
        self.model = os.fspath(model)
        self.socket_path = os.fspath(socket_path)
        self.context = dict(arm=arm, spec=spec, worker=worker)
        self.arm_args = ("--worlds", str(worlds), "--cands", str(cands), "--stride", str(stride),
                         *(("--cap", str(cap)) if cap is not None else ()))

    def inference_server(self, checkpoint, *, device, precision=FP32_STRICT, **kw):
        if precision != FP32_STRICT:
            raise ValueAuditPrecisionError(f"value_audit는 {FP32_STRICT}만 허용한다(받은 값 {precision!r})")
        return super().inference_server(checkpoint, device=device, precision=precision, **kw)

    def run_chunk(self, seeds, out, *, count, start=0, restart_server=None):
        """바이너리가 출력 파일의 런 줄로 재개하므로 재시도는 같은 파일에 이어 쓴다. 반환은 `sts2eval.run/1` 기록."""
        expected = _seed_list(seeds)[start:start + count]
        if len(expected) != count or len(set(expected)) != count:
            raise ValueError("시드 범위가 잘못되었거나 청크에 중복이 있습니다")
        cmd = self.command(seeds, out, start=start, count=count)
        for attempt in range(2):
            proc = subprocess.run(cmd)
            if proc.returncode == 2:            # 모델(추론 서버) 접속 실패
                if attempt == 0 and restart_server is not None:
                    restart_server()
                    continue
                raise InferenceUnavailable(f"value_audit 종료 코드 2, 원본 {out}")
            proc.check_returncode()
            break
        records = adapt_value_audit(load_value_audit([out]), **self.context)
        if [r["key"]["seed"] for r in records] != expected:
            raise ValueError(f"청크 시드와 출력이 다릅니다: {out}")
        return records


def load_value_audit(paths: Iterable[str | os.PathLike]) -> list[dict]:
    """JSONL 파일 또는 디렉터리(하위 `*.jsonl` 전부)의 원본 줄. 잘린 줄은 건너뛴다(value_audit.py의 `load`와 같다)."""
    rows = []
    for p in map(os.fspath, paths):
        files = sorted(glob.glob(os.path.join(p, "**", "*.jsonl"), recursive=True)) if os.path.isdir(p) else [p]
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return rows


def adapt_value_audit(rows: Iterable[dict], *, arm=AUDIT, asc=10, character="FOOL", spec=None, worker=None) -> list[dict]:
    """원본 줄 → 런마다 `sts2eval.run/1` 기록 하나. 결정 줄은 그 런 기록의 `hooks.value_audit.decisions`에 들어간다.
    런 줄이 없는 시드(중단된 런)의 결정 줄은 버린다(바이너리의 재개 단위와 같다)."""
    pending: dict[str, list[dict]] = {}
    out = []
    for r in rows:
        if not r.get("run"):
            pending.setdefault(r.get("seed"), []).append(r)
            continue
        seed = r["seed"]
        err = r.get("err")
        key = dict(arm=arm, seed=seed, asc=asc, character=character, parent=None, tag=None, kind="run")
        result = dict(win=bool(r.get("win")), floor=r.get("floor"), act=None, stuck=err is not None, err=err, steps=None,
                      secs=r.get("s"), hp_delta=None)
        hook = {"decisions": pending.pop(seed, []), "fights": r.get("fights", []), "seen": r.get("decisions_seen"),
                "audited": r.get("audited")}
        prov = dict(spec=spec, worker=worker, driver="rust", backend="rust-eval", bin=AUDIT)
        out.append(dict(schema=SCHEMA, key=key, result=result, death=None, trace=dict(hash=None, n=None), prov=prov,
                        hooks={AUDIT: hook}))
    return out


# ---------------------------------------------------------------- 요약 ----

def on_bf16_grid(x: float) -> bool:
    """fp32 값이 bf16으로 정확히 표현되는가(하위 16비트가 0). 0과 비유한 값은 판정하지 않으므로 False."""
    if x == 0 or not math.isfinite(x):
        return False
    return struct.unpack("<I", struct.pack("<f", x))[0] & 0xFFFF == 0


def _mean(xs: Sequence[float | None]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _q(xs: Sequence[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def describe(xs: Sequence[float]) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "sd": None, "p50": None, "p90": None}
    return {"n": len(xs), "mean": st.mean(xs), "sd": st.pstdev(xs), "p50": _q(xs, 0.5), "p90": _q(xs, 0.9)}


def split_rows(rows: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """원본 줄 또는 `sts2eval.run/1` 기록 → (결정 줄, 런 줄 또는 런 훅 산출)."""
    decisions, runs = [], []
    for r in rows:
        if r.get("schema") == SCHEMA:
            if r["key"].get("parent") is not None or AUDIT not in r.get("hooks", {}):
                continue
            h = r["hooks"][AUDIT]
            decisions.extend(h.get("decisions", []))
            runs.append({"fights": h.get("fights", [])})
        elif r.get("run"):
            runs.append(r)
        else:
            decisions.append(r)
    return decisions, runs


def summarize_value_audit(rows: Iterable[dict], *, contested_prior: float = CONTESTED_PRIOR, near: float = NEAR) -> dict:
    """감사 요약(순수 함수). 입력은 `value_audit` 원본 줄이나 `adapt_value_audit` 기록. 지표 정의는 모듈 머리 주석."""
    recs, runs = split_rows(rows)
    det, res_g, res_max, cliff, gaps_c = [], [], [], [], []
    ties_c = near_n = near_ties = 0
    for r in recs:
        q1 = r["q1"]
        g = r.get("greedy") or 0
        v = r["v"]
        means = [_mean(x) for x in q1]
        if means[g] is not None:
            res_g.append(v - means[g])
            ws = [x for x in q1[g] if x is not None]
            if len(ws) >= 2 and max(ws) == min(ws):         # 결정론적 수: 월드와 무관하게 같은 다음 프레임
                det.append(abs(v - ws[0]))
        if all(m is not None for m in means):
            res_max.append(v - max(means))
        qr = _mean(r["qr"][g]) if r.get("qr") else None
        if qr is not None:
            cliff.append(v - qr)
        prior = r.get("prior", [])
        for i in range(len(means)):
            for j in range(i + 1, len(means)):
                if means[i] is None or means[j] is None:
                    continue
                gap = abs(means[i] - means[j])
                if gap <= near:
                    near_n += 1
                    near_ties += gap == 0
                if i < len(prior) and j < len(prior) and prior[i] >= contested_prior and prior[j] >= contested_prior:
                    gaps_c.append(gap)
                    ties_c += gap == 0
    drift = [f["v_last"] - f["v_post"] for run in runs for f in run.get("fights", [])
             if f.get("v_last") is not None and f.get("v_post") is not None]
    vs = [r["v"] for r in recs if r.get("v") not in (None, 0)]
    q1s = [x for r in recs for row in r["q1"] for x in row if x not in (None, 0)]
    grid_v = sum(map(on_bf16_grid, vs))
    lattice = {"v": grid_v / len(vs) if vs else None, "q1": sum(map(on_bf16_grid, q1s)) / len(q1s) if q1s else None,
               "n_v": len(vs), "n_q1": len(q1s)}
    lattice["on_grid"] = len(vs) >= GRID_MIN_N and lattice["v"] > 0.5
    mean_g, mean_max = _mean(res_g), _mean(res_max)
    rooms: dict[str, int] = {}
    for r in recs:
        rooms[r.get("room", "?")] = rooms.get(r.get("room", "?"), 0) + 1
    return {
        "decisions": len(recs), "runs": len(runs), "errors": sum(r.get("errors", 0) or 0 for r in recs), "rooms": rooms,
        "jitter": describe(det),
        "residual_greedy": describe(res_g),
        "winners_curse": {"v_minus_q1_greedy": mean_g, "v_minus_max_q1": mean_max,
                          "bias": mean_g - mean_max if mean_g is not None and mean_max is not None else None},
        "cliff": {"v_minus_qr_greedy": describe(cliff), "real_drift": describe(drift)},
        "ties": {"contested_pairs": len(gaps_c), "tie_rate": ties_c / len(gaps_c) if gaps_c else None,
                 "contested_gap_p50": _q(gaps_c, 0.5), "near": near, "near_pairs": near_n,
                 "near_tie_rate": near_ties / near_n if near_n else None},
        "lattice": lattice,
    }


def _f(x: float | None, nd: int = 4, sign: bool = True) -> str:
    return "–" if x is None else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


class ValueAudit(Aggregator):
    """`value_audit` 명세의 집계기. 수집 정밀도는 `fp32_strict`만 받고, 입력이 `bf16` 격자 위면 거부한다."""
    name = AUDIT
    precision = FP32_STRICT

    def __init__(self, contested_prior: float = CONTESTED_PRIOR, near: float = NEAR, strict: bool = True):
        self.contested_prior, self.near, self.strict = contested_prior, near, strict

    def reduce(self, records):
        s = summarize_value_audit(records, contested_prior=self.contested_prior, near=self.near)
        if self.strict and s["lattice"]["on_grid"]:
            raise ValueAuditPrecisionError(f"V의 {s['lattice']['v']:.1%}가 bf16 격자 위다. fp32_strict 서버로 다시 수집한다")
        return s

    def render(self, summary, names=None):
        t, c, w, lat = summary["ties"], summary["cliff"], summary["winners_curse"], summary["lattice"]
        rows = [
            ["1스텝 지터 중앙값", _f(summary["jitter"]["p50"], sign=False), summary["jitter"]["n"]],
            ["한 수 잔차 평균(V − Q1 그리디)", _f(w["v_minus_q1_greedy"]), summary["residual_greedy"]["n"]],
            ["승자의 저주(V − max Q1)", _f(w["v_minus_max_q1"]), summary["residual_greedy"]["n"]],
            ["전투 종료 절벽(V − QR 그리디)", _f(c["v_minus_qr_greedy"]["mean"]), c["v_minus_qr_greedy"]["n"]],
            ["실제 궤적 절벽(전투 마지막 − 전투 뒤)", _f(c["real_drift"]["mean"]), c["real_drift"]["n"]],
            ["경합 형제 동점률", _f(t["tie_rate"], sign=False), t["contested_pairs"]],
            ["경합 형제 q1 격차 중앙값", _f(t["contested_gap_p50"], sign=False), t["contested_pairs"]],
            ["근접 형제 완전 동점률", _f(t["near_tie_rate"], sign=False), t["near_pairs"]],
            ["bf16 격자 비율(V)", _f(lat["v"], sign=False), lat["n_v"]],
        ]
        text = (f"# 가치 감사\n\n- 결정 {summary['decisions']:,}개, 런 {summary['runs']:,}판, 롤아웃 오류 {summary['errors']:,}건\n\n"
                + md_table(["지표", "값", "표본"], rows, "lrr"))
        return Report(self.name, text, {self.name: (["metric", "value", "n"], rows)})
