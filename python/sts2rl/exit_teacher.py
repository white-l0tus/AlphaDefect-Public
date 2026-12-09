"""ExIt 교사(Gate 0 v2와 이후 Async 교사 공용)의 순수 함수 모듈. 설계 `design_exit_gate0_v2_20261209.md` 2–4절.

입력은 관측 형식 27의 `Obs`와 정책·생존 헤드 로짓뿐이며 특권 토큰은 읽지 않는다. 엔진·torch에 의존하지 않는다(numpy만).
  층위(stratum)   stratum_of · STRATUM_CFG(층위별 문턱·시드 수) · combat_sampled(blake2b 전투 표집)
  전투 필터       should_trigger_fight(p_die_here, hp, door_pcal)
  결정 트리거     FightTracker(T1–T5, 턴당 3 / 전투당 60·25 상한)
  후보 예약       reserve_candidates(greedy, top-2, END_TURN, best_potion)
  보정            PwinCalibrator(막별 Platt p_cal, 전투 사망 확률), ece / brier, 검증 게이트
  단계 판정       prune_candidates · stage_pass · needs_stage3 · crn_seeds5
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sts2env.protocol import ActionKind, DecisionKind

SURV_MILESTONES, SURV_BINS = 4, 56       # sts2rl.model과 같아야 한다(테스트가 대조). 여기서는 torch를 끌어오지 않으려고 복제.
SURV_WIN_INDEX = 3                        # surv 로짓: [1막 보스, 2막 보스, 3막 보스1, 최종 클리어, 사망 층 0–54 + 클리어]
SURV_DIE_FIRST = SURV_MILESTONES
CALIBRATOR_VERSION = 1

# ---------------------------------------------------------------- 층위(2.2, 3.4)

STRATA = ("A1E", "A1B", "A2E", "A2B", "A3E", "A3B1", "A3B2")
OPTIONAL_STRATA = ("A1M", "A2M", "A3M")       # --rooms에 Monster를 명시했을 때만(설계에 확률 규정 없음: 같은 막 정예와 같게 둔다)
ALL_STRATA = STRATA + OPTIONAL_STRATA
GROUPS = ("A1", "A2", "A3")
GROUP_QUOTA = {"A1": 40, "A2": 25, "A3": 40}      # 2.1: 필수 층위 정원
ROOM_CODE = {"Elite": "E", "Boss": "B", "Monster": "M"}


def stratum_of(room: str | None, act: int, boss_ordinal: int = 0) -> str | None:
    """층위 키. act는 0부터, boss_ordinal은 런 안에서 이 막의 보스 전투 순번(0부터). 대상이 아니면 None."""
    if room not in ROOM_CODE or act not in (0, 1, 2):
        return None
    if room == "Boss" and act == 2:
        return "A3B1" if boss_ordinal == 0 else "A3B2"
    return f"A{act + 1}{ROOM_CODE[room]}"


def group_of(stratum: str) -> str:
    return stratum[:2]


@dataclass(frozen=True)
class StratumCfg:
    sample_prob: float        # 전투 표집 확률
    always: bool              # 전투 위험 필터 면제(보스)
    k: int
    m1a: int
    m1b: int
    m2: int
    m3: int
    m_holdout: int
    gain_s1: float
    gain_all: float
    gain_s2: float
    t_all: float
    joint: bool               # 2보스 종료까지 롤아웃
    p_greedy_trigger: float   # T3 불확실 문턱
    max_decs_fight: int

    @property
    def m1(self) -> int:
        return self.m1a + self.m1b


def _cfg(prob, always, big=False, joint=False) -> StratumCfg:
    if big:
        return StratumCfg(prob, always, 4, 3, 3, 12, 16, 48, 0.020, 0.030, 0.015, 1.8, joint, 0.90, 60)
    return StratumCfg(prob, always, 4, 2, 2, 8, 12, 32, 0.020, 0.035, 0.020, 2.0, False, 0.85, 25)


STRATUM_CFG = {
    "A1E": _cfg(0.50, False), "A1B": _cfg(0.50, True),
    "A2E": _cfg(0.75, False), "A2B": _cfg(0.75, True),
    "A3E": _cfg(1.00, False), "A3B1": _cfg(1.00, True, big=True, joint=True), "A3B2": _cfg(1.00, True, big=True),
    "A1M": _cfg(0.50, False), "A2M": _cfg(0.75, False), "A3M": _cfg(1.00, False),
}
GAIN_PRUNE = -0.05          # m1a 뒤 이 값 미만인 비탐욕 후보는 m1b에서 뺀다
GAIN_ALL_LOOSE = 0.010      # --holdout-scope stage2_loose: 2단계 진입 국면 중 gain_all ≥ 이 값이면 보류 재측정
T_BORDER_MIN = 1.0          # m3 경계 확장: 1.0 ≤ t_all < t 문턱
M_TRUTH = 32


def _u64(*parts) -> float:
    h = hashlib.blake2b("|".join(str(p) for p in parts).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0 ** 64


def combat_sampled(run_seed: str, floor: int, prob: float) -> bool:
    """전투 표집 여부. blake2b(seed, floor)로 정해 재현 가능하다. prob ≥ 1이면 항상."""
    return prob >= 1.0 or _u64(run_seed, floor, "sample") < prob


def crn_seeds5(run_seed: str, step: int, m1: int, m2: int, m3: int, m_holdout: int, m_truth: int = M_TRUTH) -> dict[str, list[int]]:
    """(1단계, 2단계, 3단계, 보류, 종단 진실)의 reseed 정수. 서로소인 0이 아닌 uint32이고 (런 시드, 걸음)으로 정해진다."""
    key = int.from_bytes(hashlib.blake2b(f"{run_seed}|{step}|v2".encode(), digest_size=16).digest(), "little")
    rng = np.random.default_rng(key)
    sizes = {"m1": m1, "m2": m2, "m3": m3, "holdout": m_holdout, "truth": m_truth}
    seen: dict[int, None] = {}
    while len(seen) < sum(sizes.values()):
        seen[int(rng.integers(1, 1 << 32))] = None
    flat, out, pos = list(seen), {}, 0
    for name, n in sizes.items():
        out[name] = flat[pos:pos + n]
        pos += n
    return out


# ---------------------------------------------------------------- 전투 위험 필터(4.1)

DANGER_P_ELITE, DANGER_HP_ELITE, DANGER_P_MONSTER, SKIP_PWIN = 0.04, 0.50, 0.10, 0.94


def should_trigger_fight(stratum: str, *, p_die_here: float, hp: int, max_hp: int, door_pcal: float,
                         danger_p: float = DANGER_P_ELITE, danger_hp: float = DANGER_HP_ELITE,
                         danger_p_monster: float = DANGER_P_MONSTER, skip_pwin: float = SKIP_PWIN) -> bool:
    """이 전투를 감사 대상으로 올리는가(표집 확률 적용 전). 보스는 항상, 정예는 p_die_here ≥ 0.04 또는 hp ≤ 50%, 일반은 p_die_here ≥ 0.10.
    공통 제외: 문 앞 보정 승률 ≥ skip_pwin."""
    if door_pcal >= skip_pwin:
        return False
    if STRATUM_CFG[stratum].always:
        return True
    if stratum.endswith("M"):
        return p_die_here >= danger_p_monster
    return p_die_here >= danger_p or hp <= danger_hp * max(1, max_hp)


# ---------------------------------------------------------------- 결정 트리거(4.2)

TRIGGERS = ("T2", "T5", "T4", "T3", "T1")      # 우선순위 순
TRIGGER_NAMES = {"T1": "턴 시작", "T2": "CARD_SELECT", "T3": "불확실", "T4": "포션 점검", "T5": "END_TURN 점검"}
MAX_DECS_PER_TURN = 3


class FightTracker:
    """전투 하나의 결정 트리거·상한 상태. 턴 번호는 헤더에 의존하지 않고 직접 센다(전투 시작 또는 직전 행동이 END_TURN이면 새 턴)."""

    def __init__(self, stratum: str):
        self.cfg = STRATUM_CFG[stratum]
        self.turn_idx = 0
        self.new_turn = True          # 이 턴의 첫 COMBAT 결정을 아직 안 봤다
        self.potion_fired = False     # T4: 이 턴에서 조건이 이미 한 번 참이었다
        self.decs_turn = 0
        self.decs_fight = 0

    def triggers(self, decision: int, cand_kinds, a0: int, p_greedy: float) -> list[str]:
        """이 결정에 걸리는 트리거(우선순위 순). 턴당 1회 규칙(T1, T4)의 상태를 갱신한다."""
        kinds = np.asarray(cand_kinds)
        hit = []
        if int(decision) == DecisionKind.CARD_SELECT:
            hit.append("T2")
        has_play = bool(((kinds == ActionKind.PLAY_CARD) | (kinds == ActionKind.USE_POTION)).any())
        if kinds[a0] == ActionKind.END_TURN and has_play:
            hit.append("T5")
        if (kinds == ActionKind.USE_POTION).any() and kinds[a0] != ActionKind.USE_POTION and not self.potion_fired:
            hit.append("T4")
            self.potion_fired = True
        if p_greedy < self.cfg.p_greedy_trigger:
            hit.append("T3")
        if int(decision) == DecisionKind.COMBAT and self.new_turn:
            hit.append("T1")
        if int(decision) == DecisionKind.COMBAT:
            self.new_turn = False
        return [t for t in TRIGGERS if t in hit]

    def admit(self) -> bool:
        """턴·전투 상한 안인가(도착 순서대로, 우선순위가 높은 트리거라도 상한을 뚫지 못한다)."""
        return self.decs_turn < MAX_DECS_PER_TURN and self.decs_fight < self.cfg.max_decs_fight

    def consume(self) -> None:
        """결정 하나를 감사했다(여러 트리거가 걸렸어도 하나로 센다)."""
        self.decs_turn += 1
        self.decs_fight += 1

    def after_action(self, kind: int) -> None:
        if int(kind) == ActionKind.END_TURN:
            self.turn_idx += 1
            self.new_turn, self.potion_fired, self.decs_turn = True, False, 0


# ---------------------------------------------------------------- 후보 예약(4.3)

def softmax(logits) -> np.ndarray:
    x = np.asarray(logits, np.float64)
    e = np.exp(x - x[np.isfinite(x)].max())
    return e / e.sum()


def class_mass(probs, cls) -> dict[int, float]:
    mass: dict[int, float] = {}
    for c, k in enumerate(cls):
        mass[int(k)] = mass.get(int(k), 0.0) + float(probs[c])
    return mass


def reserve_candidates(cand_kinds, logits, cls, k: int = 4, decision: int = DecisionKind.COMBAT) -> dict:
    """등가 부류를 만든 뒤 [greedy, top-2, END_TURN, best_potion, 확률 순]으로 k개까지 채운다. 같은 부류는 한 번만 들어간다.
    DISCARD_POTION은 후보가 아니다. CARD_SELECT 등 COMBAT이 아닌 결정에서는 END_TURN·포션 역할이 없다.
    반환 {"cands", "roles", "p_greedy", "n_classes"}. cands[0]은 탐욕 수 a0(argmax 후보), 나머지는 부류 대표(번호가 가장 작은 후보)."""
    kinds = np.asarray(cand_kinds)
    n = len(kinds)
    lg = np.asarray(logits, np.float64)[:n]
    pr = softmax(lg)
    mass = class_mass(pr, cls)
    a0 = int(np.argmax(lg))
    chosen, roles, used = [a0], ["greedy"], {int(cls[a0])}

    def add(c: int, role: str) -> None:
        chosen.append(c)
        roles.append(role)
        used.add(int(cls[c]))

    reps = sorted((r for r in mass if r not in used and kinds[r] != ActionKind.DISCARD_POTION and mass[r] > 0), key=lambda r: (-mass[r], r))
    if reps and len(chosen) < k:
        add(reps[0], "top2")
    if int(decision) == DecisionKind.COMBAT:
        ends = [r for r in range(n) if kinds[r] == ActionKind.END_TURN and int(cls[r]) not in used and cls[r] == r]
        if ends and len(chosen) < k:
            add(ends[0], "end_turn")
        pots = sorted((r for r in mass if r not in used and kinds[r] == ActionKind.USE_POTION and mass[r] > 0), key=lambda r: (-mass[r], r))
        if pots and len(chosen) < k:
            add(pots[0], "potion")
    for r in sorted((r for r in mass if r not in used and kinds[r] != ActionKind.DISCARD_POTION and mass[r] > 0), key=lambda r: (-mass[r], r)):
        if len(chosen) >= k:
            break
        add(r, "fill")
    return {"cands": chosen, "roles": roles, "p_greedy": mass[int(cls[a0])], "n_classes": len(mass)}


# ---------------------------------------------------------------- 보정(3.2)

BUCKETS = ("act1", "act2", "act3_pre", "act3_post_b1")
MIN_FIT = 20            # 버킷 표본이 이보다 적으면 항등(a=1, b=0)으로 두고 보고서에 표시한다
Z_CLIP = 30.0
P_EPS = 1e-6


def bucket_of(act: int, bosses_beaten: int) -> str:
    """보정 버킷. act는 0부터, bosses_beaten은 본 막에서 이미 이긴 보스 수(헤더 24). 3막 2보스 종료는 종단 점수라 버킷이 필요 없다."""
    if act <= 0:
        return "act1"
    if act == 1:
        return "act2"
    return "act3_post_b1" if bosses_beaten >= 1 else "act3_pre"


def sigmoid(z):
    z = np.clip(np.asarray(z, np.float64), -Z_CLIP * 10, Z_CLIP * 10)
    return np.exp(-np.logaddexp(0.0, -z))


def logit(p, eps: float = P_EPS):
    p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def win_logit(surv_row) -> float:
    return float(np.asarray(surv_row, np.float64)[SURV_WIN_INDEX])


def die_prob_raw(surv_row, floor: int) -> float:
    """surv 사망 층 분포에서 이 층 확률 softmax(surv[4:])[floor]. 층은 0..SURV_BINS−2로 자른다(aux_phases와 같다)."""
    x = np.asarray(surv_row, np.float64)[SURV_DIE_FIRST:SURV_DIE_FIRST + SURV_BINS]
    return float(softmax(x)[int(np.clip(floor, 0, SURV_BINS - 2))])


def fit_platt(z, y, l2: float = 1.0, iters: int = 100) -> tuple[float, float]:
    """σ(a·z + b)의 로지스틱 적합(뉴턴법). 정규화 l2/2·((a−1)² + b²): 항등 보정 쪽으로 당긴다. 초기값 a=1, b=0."""
    z, y = np.clip(np.asarray(z, np.float64), -Z_CLIP, Z_CLIP), np.asarray(y, np.float64)
    w = np.array([1.0, 0.0])
    X = np.stack([z, np.ones_like(z)], 1)
    prior = np.array([1.0, 0.0])
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) + l2 * (w - prior)
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(2)
        step = np.linalg.solve(H, g)
        w = w - step
        if float(np.abs(step).max()) < 1e-10:
            break
    return float(w[0]), float(w[1])


def ece(p, y, bins: int = 10) -> float:
    """등폭 구간 기대 보정 오차."""
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    if not len(p):
        return 0.0
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(bins) if (idx == b).any()) / len(p))


def brier(p, y) -> float:
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    return float(((p - y) ** 2).mean()) if len(p) else 0.0


class CalibratorError(RuntimeError):
    """보정기를 쓸 수 없다(체크포인트 해시·버전 불일치, 형식)."""


class PwinCalibrator:
    """버킷별 Platt p_cal = σ(a·z + b), z = surv[3](최종 클리어 로짓). 전투 사망 확률 p_die_here는 logit(raw)에 단일 Platt."""

    def __init__(self, win: dict[str, tuple[float, float, int]], die: tuple[float, float, int], ckpt_sha256: str = ""):
        if set(win) != set(BUCKETS):
            raise CalibratorError(f"버킷이 {BUCKETS}이어야 한다: {sorted(win)}")
        self.win = {k: (float(v[0]), float(v[1]), int(v[2])) for k, v in win.items()}
        self.die = (float(die[0]), float(die[1]), int(die[2]))
        self.ckpt_sha256 = ckpt_sha256

    @classmethod
    def identity(cls, ckpt_sha256: str = "") -> PwinCalibrator:
        return cls({b: (1.0, 0.0, 0) for b in BUCKETS}, (1.0, 0.0, 0), ckpt_sha256)

    @classmethod
    def fit(cls, win_rows: dict[str, tuple], die_rows: tuple, ckpt_sha256: str = "", l2: float = 1.0) -> PwinCalibrator:
        """win_rows[버킷] = (z, y), die_rows = (z_die, y). 표본이 MIN_FIT 미만인 버킷은 항등."""
        win = {}
        for b in BUCKETS:
            z, y = (np.asarray(x) for x in win_rows.get(b, ([], [])))
            win[b] = (*fit_platt(z, y, l2), len(z)) if len(z) >= MIN_FIT else (1.0, 0.0, len(z))
        zd, yd = (np.asarray(x) for x in die_rows)
        die = (*fit_platt(zd, yd, l2), len(zd)) if len(zd) >= MIN_FIT else (1.0, 0.0, len(zd))
        return cls(win, die, ckpt_sha256)

    def p_win(self, bucket: str, z) -> float | np.ndarray:
        a, b, _ = self.win[bucket]
        out = sigmoid(a * np.clip(np.asarray(z, np.float64), -Z_CLIP, Z_CLIP) + b)
        return float(out) if np.ndim(out) == 0 else out

    def p_die(self, raw_prob) -> float | np.ndarray:
        a, b, _ = self.die
        out = sigmoid(a * logit(raw_prob) + b)
        return float(out) if np.ndim(out) == 0 else out

    def to_dict(self) -> dict:
        return {"version": CALIBRATOR_VERSION, "ckpt_sha256": self.ckpt_sha256,
                "win": {b: {"a": v[0], "b": v[1], "n": v[2]} for b, v in self.win.items()},
                "die": {"a": self.die[0], "b": self.die[1], "n": self.die[2]}}

    @classmethod
    def from_dict(cls, d: dict, ckpt_sha256: str | None = None) -> PwinCalibrator:
        if d.get("version") != CALIBRATOR_VERSION:
            raise CalibratorError(f"보정기 버전 {d.get('version')} ≠ {CALIBRATOR_VERSION}")
        if ckpt_sha256 is not None and d.get("ckpt_sha256") != ckpt_sha256:
            raise CalibratorError(f"보정기가 다른 체크포인트용이다(보정기 {str(d.get('ckpt_sha256'))[:12]} ≠ 현재 {ckpt_sha256[:12]}): 다시 맞출 것")
        return cls({b: (v["a"], v["b"], v["n"]) for b, v in d["win"].items()}, (d["die"]["a"], d["die"]["b"], d["die"]["n"]), d.get("ckpt_sha256", ""))

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path, ckpt_sha256: str | None = None) -> PwinCalibrator:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), ckpt_sha256)


def split_runs(run_ids, frac: float = 0.2) -> np.ndarray:
    """런 단위 보류 여부 불리언 배열(blake2b로 정해 재현 가능)."""
    return np.array([_u64(r, "calib-split") < frac for r in run_ids], bool)


ECE_MAX = 0.05


def calibration_report(win: dict[str, dict], die: dict, calibrator: PwinCalibrator, *, ece_max: float = ECE_MAX, holdout_frac: float = 0.2) -> dict:
    """win[버킷] = {"run": [...], "z": [...], "y": [...]}, die = 같은 형식. 런 단위 보류 20%에서 검증 게이트를 계산한다.

    버킷마다 (원값 평균, 보정 평균, 실측 그리디 승률, a, b)와 보류의 ECE·Brier(원값 대 보정). 게이트: 보류 ECE ≤ ece_max 이고 Brier 개선(보정 < 원값),
    단 표본이 모자라 항등인 버킷(n < MIN_FIT)은 판정 불가로 두고 통과로 세지 않는다 — `unfit`에 적는다.
    train 분할로 맞춘 임시 보정기를 보류로 검증한 뒤, 전달받은 최종 보정기(전체 데이터)의 계수를 표에 싣는다."""
    rep = {"buckets": {}, "gate": {"ece_max": ece_max, "holdout_frac": holdout_frac}}
    ok, unfit = True, []
    train_rows, hold_rows = {}, {}
    for b in BUCKETS:
        d = win.get(b, {"run": [], "z": [], "y": []})
        z, y = np.asarray(d["z"], np.float64), np.asarray(d["y"], np.float64)
        hold = split_runs(d["run"], holdout_frac) if len(z) else np.zeros(0, bool)
        train_rows[b], hold_rows[b] = (z[~hold], y[~hold]), (z[hold], y[hold])
    dz, dy = np.asarray(die["z"], np.float64), np.asarray(die["y"], np.float64)
    dhold = split_runs(die["run"], holdout_frac) if len(dz) else np.zeros(0, bool)
    tmp = PwinCalibrator.fit(train_rows, (dz[~dhold], dy[~dhold]))
    for b in BUCKETS:
        z, y = hold_rows[b]
        zt, yt = train_rows[b]
        a, bb, n = calibrator.win[b]
        raw = sigmoid(z)
        cal = np.asarray(tmp.p_win(b, z)) if len(z) else raw
        row = {"n": len(zt) + len(z), "n_holdout": len(z), "raw_mean": float(sigmoid(np.concatenate([zt, z])).mean()) if n else 0.0,
               "cal_mean": float(np.asarray(calibrator.p_win(b, np.concatenate([zt, z]))).mean()) if n else 0.0,
               "greedy_win_rate": float(np.concatenate([yt, y]).mean()) if n else 0.0, "a": a, "b": bb,
               "holdout_ece_raw": ece(raw, y), "holdout_ece_cal": ece(cal, y),
               "holdout_brier_raw": brier(raw, y), "holdout_brier_cal": brier(cal, y)}
        row["pass"] = bool(len(z) >= 5 and n >= MIN_FIT and row["holdout_ece_cal"] <= ece_max and row["holdout_brier_cal"] < row["holdout_brier_raw"])
        if n < MIN_FIT or len(z) < 5:
            unfit.append(b)
        ok &= row["pass"]
        rep["buckets"][b] = row
    rawd = sigmoid(dz[dhold]) if dhold.any() else np.zeros(0)       # die 입력 z는 이미 logit(raw)
    cald = np.asarray(tmp.p_die(sigmoid(dz[dhold]))) if dhold.any() else rawd
    rep["die"] = {"n": len(dz), "a": calibrator.die[0], "b": calibrator.die[1], "base_rate": float(dy.mean()) if len(dy) else 0.0,
                  "holdout_ece_raw": ece(rawd, dy[dhold]) if dhold.any() else 0.0, "holdout_ece_cal": ece(cald, dy[dhold]) if dhold.any() else 0.0}
    rep["gate"].update(passed=bool(ok), unfit=unfit)
    return rep


# ---------------------------------------------------------------- 단계 판정(3.4)

def prune_candidates(gains_m1a: dict[int, float], threshold: float = GAIN_PRUNE) -> list[int]:
    """m1a 뒤 짝 평균 이득이 threshold 미만인 비탐욕 후보를 뺀 생존 후보(입력 순서 유지). 비어 있으면 국면을 종료한다."""
    return [a for a, g in gains_m1a.items() if g >= threshold]


def stage_pass(cfg: StratumCfg, *, gain_all: float, gain_s2: float, t_all: float, dv_cal: float | None) -> bool:
    """방출 조건: gain_all · gain_s2 · t_all 층위 문턱 + dv_cal > 0."""
    return bool(gain_all >= cfg.gain_all and gain_s2 >= cfg.gain_s2 and t_all >= cfg.t_all and dv_cal is not None and dv_cal > 0.0)


def needs_stage3(cfg: StratumCfg, *, gain_all: float, t_all: float) -> bool:
    """경계 확장 m3 진입: gain_all ≥ 문턱이고 1.0 ≤ t_all < t 문턱(1회 한정은 호출자가 지킨다)."""
    return bool(gain_all >= cfg.gain_all and T_BORDER_MIN <= t_all < cfg.t_all)


def odds(p: float, eps: float = 1e-4) -> float:
    p = min(max(p, eps), 1 - eps)
    return p / (1 - p)


def cfg_dict(stratum: str) -> dict:
    return asdict(STRATUM_CFG[stratum])
