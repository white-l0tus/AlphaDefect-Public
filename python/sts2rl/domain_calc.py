"""Python 전용 도메인 계산기(Proposal 3, 2026-12-09). ModelConfig.domain_calc.

조립(features.collate_ragged)에서 공개 정보만으로 계산한 고정 폭 특징 두 가지를 배치에 붙이고, 망은 0으로 초기화한 편향 없는 사영으로 읽는다.

- glob_dc [G, 32] (float32, 유한값, 잘라 낸 범위): 전역 기록(Batch.glob_tok) 순서. 전역 기록 임베딩에 더해져(인코더 앞) 정책·가치·공개 가치가 모두 본다.
  - 0–19  다음 손패 예측(전투 중에만, 그 밖은 0): 지금 턴을 끝내면 버린 더미로 가는 손패(보존·휘발 제외)까지 넣은 2단계 초기하 분포
          (뽑을 더미에서 먼저, 모자라면 버린 더미를 섞어 나머지). 0 방어 카드 ≥1, 1 공격 ≥1, 2 스킬 ≥1, 3 파워 ≥1, 4 저주·상태 ≥1 확률,
          5 기대 방어 log1p/4, 6 기대 피해 log1p/4, 7 기대 비용/5, 8 기대 비용/다음 턴 에너지, 9 지금 들어오는 적 의도 피해/최대 HP,
          10 다음 적 턴 예상 피해(행동 예고 1단계 × 확률)/최대 HP, 11 다음 턴 방어 부족분/최대 HP, 12 재섞기 발생, 13 재섞기까지 턴 수/5,
          14–17 뽑을·버린·손패·소멸 더미 비율, 18 다음 손패 장수/10, 19 전투 중 표지.
          뽑을 더미는 카드 ID 순으로 나오고(순서 비공개) 특권 열(tok_priv)은 읽지 않는다: 뽑기 순서 누설 없음.
  - 20–25 보스 페이스: 마지막 막 첫 보스 × HP 비율, × 포션 비율, 최종 보스 × HP 비율, × 포션 비율, 막 진행도 × HP 비율, × 포션 비율.
  - 26–31 덱 곡선(局外 덱, 전투 중에는 전투 더미 합): 5장 초기하 P(방어 0), P(공격 0), P(기본+저주·상태 ≥ 2), 덱 크기/(10 + 층/2),
          강화 비율, 평균 비용/3.
- cand_dc [C, 8] (float32): 후보가 덱 맥락의 카드(局外 결정에서 기록 A가 카드)를 가리킬 때만, 그 밖은 0.
  0 덱 안 같은 ID 미강화 사본/5, 1 강화 사본/5, 2 전체 사본/5(자기 자신이 덱에 있으면 뺀다; 형식 29 局外 후보 14–15와 같은 개념이지만
  형식 27의 풀에도 나온다), 3 덱 안 같은 유형 비율, 4 비용 − 덱 평균 비용(/3), 5 희귀도 점수, 6 파워 여부, 7 유효 표지.

카드 유형·희귀도는 내용 목록(engine/catalog/<게임 버전>/catalog.json, 공개)을 어휘 ID로 찾는다. 정수 조합은 log-팩토리얼 표로 계산한다(lgamma).
domain_calc=False 이면 collate_ragged 는 이 모듈을 부르지 않고 Batch 의 두 필드는 None 이다(기존 배치와 비트 단위로 같음, 추가 비용 0).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn

from sts2env.protocol import TokenKind, Zone

GLOB_DC, CAND_DC = 32, 8
HAND_DEFAULT = 5            # 형식 18 이전(헤더 31·33 없음)의 다음 손패 장수
OOC_HAND = 5                # 덱 곡선의 가상 첫 손패
ACT_FLOORS = 17.0           # 막 진행도의 근사 분모(막마다 대략 17층)
LOG_FACT_N = 1024           # log(n!) 표 크기: 카드 수가 이를 넘으면 잘라 낸다

# 카드 유형 코드
T_UNK, T_ATTACK, T_SKILL, T_POWER, T_CURSE, T_STATUS = 0, 1, 2, 3, 4, 5
_TYPE = {"Attack": T_ATTACK, "Skill": T_SKILL, "Power": T_POWER, "Curse": T_CURSE, "Status": T_STATUS}
_RARITY = {"Basic": 0.0, "Common": 0.33, "Uncommon": 0.67, "Rare": 1.0, "Ancient": 1.0, "Event": 0.5, "Token": 0.25,
           "Quest": 0.5, "Status": -0.5, "Curse": -1.0}
# glob_dc 열별 범위: 확률·비율 [0, 1], 비율이 1을 넘을 수 있는 열(피해/최대 HP, 덱 크기 비 등)은 [0, 3], 13 재섞기까지 턴 수 [0, 2]
_HI = np.ones(GLOB_DC); _HI[[5, 6, 7, 8, 9, 10, 11, 29, 31]] = 3.0; _HI[13] = 2.0
_LO = np.zeros(GLOB_DC)
_CLO = np.array([0, 0, 0, 0, -2, -1, 0, 0], np.float64)     # cand_dc 열별 범위
_CHI = np.array([2, 2, 2, 1, 2, 1, 1, 1], np.float64)
_LOGF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, LOG_FACT_N + 1, dtype=np.float64)))])     # log(n!), n = 0..LOG_FACT_N


@lru_cache(maxsize=4)
def card_tables(version: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """어휘 ID → (유형 코드 int8, 희귀도 점수 float32, 기본·저주·상태 여부 bool). 목록이 없으면 빈 표(모두 미상)."""
    from sts2env.gamever import catalog_path
    try:
        doc = json.loads(catalog_path(version).read_text(encoding="utf-8"))
    except OSError:
        return np.zeros(1, np.int8), np.zeros(1, np.float32), np.zeros(1, bool)
    cards = [e for e in doc["entities"] if e.get("category") == "CARD" and e.get("id", -1) > 0]
    n = max([int(doc.get("vocab_size", 0))] + [e["id"] + 1 for e in cards])
    typ, rar, junk = np.zeros(n, np.int8), np.zeros(n, np.float32), np.zeros(n, bool)
    for e in cards:
        i = e["id"]
        typ[i] = _TYPE.get(e.get("type"), T_UNK)
        rar[i] = _RARITY.get(e.get("rarity"), 0.5)
        junk[i] = e.get("rarity") == "Basic" or typ[i] in (T_CURSE, T_STATUS)
    return typ, rar, junk


def _logc(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    """log C(n, k) (0 ≤ k ≤ n 가정, 정수 배열)."""
    n = np.minimum(n, LOG_FACT_N); k = np.minimum(k, n)
    return _LOGF[n] - _LOGF[k] - _LOGF[n - k]


def hyp0(N: np.ndarray, K: np.ndarray, n: np.ndarray) -> np.ndarray:
    """N장 중 K장이 표적일 때 n장을 비복원 추출해 표적이 0장일 확률 C(N−K, n)/C(N, n). N−K < n 이면 0, n ≤ 0 이면 1."""
    N = N.astype(np.int64); K = np.minimum(K.astype(np.int64), N); n = np.minimum(n.astype(np.int64), N)
    ok = (N - K) >= n
    return np.where(ok, np.exp(_logc(N - K, np.where(ok, n, 0)) - _logc(N, n)), 0.0)


def hyp1(N: np.ndarray, K: np.ndarray, n: np.ndarray) -> np.ndarray:
    """표적이 정확히 1장일 확률 K·C(N−K, n−1)/C(N, n)."""
    N = N.astype(np.int64); K = np.minimum(K.astype(np.int64), N); n = np.minimum(n.astype(np.int64), N)
    ok = (K >= 1) & (n >= 1) & ((N - K) >= n - 1)
    lv = np.log(np.maximum(K, 1)) + _logc(N - K, np.where(ok, n - 1, 0)) - _logc(N, n)
    return np.where(ok, np.exp(lv), 0.0)


def _seg_sum(step: np.ndarray, w: np.ndarray, N: int) -> np.ndarray:
    return np.bincount(step, weights=w, minlength=N) if len(step) else np.zeros(N)


# 카드 속성 행(W)과 기본 구역 코드: 카드마다 기본 구역 하나(겹침 없음) → 단계 × 구역 × 속성 합을 bincount 13번으로 낸 뒤 더미는 구역의 합으로 만든다
A_ONE, A_BLK, A_ATK, A_SKL, A_POW, A_BAD, A_BLKV, A_DMG, A_PCOST, A_UPG, A_JUNK, A_PLAY = range(12)
_N_A = 12
Z_DRAW, Z_HAND_OUT, Z_HAND_KEEP, Z_DISC, Z_EXH, Z_DECK, Z_PLAY, Z_OTHER = range(8)     # Z_HAND_OUT: 턴 끝에 버린 더미로 갈 손패
_N_Z = 8
_ZMAP = np.full(64, Z_OTHER, np.int64)
for _z in (Zone.DRAW, Zone.DRAW_TOP1, Zone.DRAW_TOP2, Zone.DRAW_TOP3):
    _ZMAP[_z] = Z_DRAW
_ZMAP[Zone.HAND], _ZMAP[Zone.DISCARD], _ZMAP[Zone.EXHAUST], _ZMAP[Zone.DECK], _ZMAP[Zone.PLAY] = Z_HAND_OUT, Z_DISC, Z_EXH, Z_DECK, Z_PLAY
P_DRAW = (Z_DRAW,)
P_RESH = (Z_DISC, Z_HAND_OUT)                                   # 재섞기 대상: 버린 더미 + 턴 끝에 버려질 손패(보존·휘발 제외)
P_HAND = (Z_HAND_OUT, Z_HAND_KEEP)
P_CPILE = (Z_DRAW, Z_HAND_OUT, Z_HAND_KEEP, Z_DISC, Z_EXH, Z_PLAY)
_IS_CPILE = np.isin(np.arange(_N_Z), P_CPILE)
_CARD_COLS = np.array([0, 1, 3, 5, 6, 9, 10, 12, 16, 17])      # 비용, X 비용, 강화, 피해, 방어, 휘발, 보존, 사용 불가, 현재 피해, 현재 방어


def compute(r, step_t: np.ndarray, glob_tok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(glob_dc [G, 32], cand_dc [C_all, 8]). r: features.Ragged(헤더는 HEADER_INTS 열로 채운 것), step_t: 기록별 단계 번호,
    glob_tok: 전역 기록의 배치 번호. cand_dc 는 r.cand_ints 의 행 순서(중복 제거 전)이며 호출하는 쪽이 keep 으로 거른다."""
    N = len(r.header)
    h = r.header.astype(np.int64)
    ti, tf = r.tok_ints, r.tok_feats
    if tf.shape[1] < 23:        # 옛 형식(기록 특징 20·22열)으로 저장된 궤적: 읽는 열(최대 22)까지 0으로 채운다
        tf = np.pad(tf, ((0, 0), (0, 23 - tf.shape[1])))
    kind, zone = ti[:, 0], ti[:, 2]
    typ_t, rar_t, junk_t = card_tables()
    V = len(typ_t)
    out = np.zeros((N, GLOB_DC), np.float64)

    # ---- 카드 속성(카드 기록만)
    ci = np.flatnonzero(kind == TokenKind.CARD)
    n = len(ci)
    cs = step_t[ci]
    cid = np.minimum(np.maximum(ti[ci, 1].astype(np.int64), 0), V - 1)
    ctyp = typ_t[cid]
    f = tf.take(ci, 0)[:, _CARD_COLS].astype(np.float64)
    c_cost, c_x, c_upg, c_dmg, c_blk, c_eth, c_ret, c_unpl, c_dmg2, c_blk2 = f.T
    blk = np.maximum(np.where(c_blk2 > 0, c_blk2, c_blk), 0.0)
    dmg = np.maximum(np.where(c_dmg2 > 0, c_dmg2, c_dmg), 0.0)
    unplayable = c_unpl > 0
    cost = np.where(c_x > 0, 0.0, np.minimum(np.maximum(c_cost, 0.0), 5.0))       # X 비용은 0으로(남은 에너지 전부)
    upg = (c_upg > 0).astype(np.float64)
    W = np.empty((_N_A, n))
    W[A_ONE] = 1.0
    W[A_BLK] = blk > 0
    W[A_ATK] = ctyp == T_ATTACK
    W[A_SKL] = ctyp == T_SKILL
    W[A_POW] = ctyp == T_POWER
    W[A_BAD] = (ctyp == T_CURSE) | (ctyp == T_STATUS)
    W[A_BLKV] = blk
    W[A_DMG] = dmg
    W[A_PLAY] = ~unplayable
    W[A_PCOST] = W[A_PLAY] * cost
    W[A_UPG] = upg
    W[A_JUNK] = junk_t[cid]
    zc = _ZMAP[np.minimum(zone[ci].astype(np.int64), 63)]
    zc[(zc == Z_HAND_OUT) & ((c_ret > 0) | (c_eth > 0))] = Z_HAND_KEEP
    key = cs * _N_Z + zc
    SZ = np.stack([np.bincount(key, weights=W[a], minlength=N * _N_Z) for a in range(_N_A)], -1).reshape(N, _N_Z, _N_A)
    S_DRAW, S_RESH, S_DECK = SZ[:, Z_DRAW], SZ[:, P_RESH].sum(1), SZ[:, Z_DECK]
    S_CPILE = SZ[:, P_CPILE].sum(1)

    # ---- 다음 손패(전투 중): 뽑을 더미에서 k1장, 모자라면 재섞은 더미에서 k2장
    in_combat = (h[:, 11] > 0).astype(np.float64)
    ver = h[:, 0]
    hsz = np.where(ver >= 19, h[:, 33], np.where(ver >= 18, h[:, 31], HAND_DEFAULT)).astype(np.float64)
    hsz = np.minimum(np.maximum(hsz, 0), 10) * in_combat
    nd, n2 = S_DRAW[:, A_ONE], S_RESH[:, A_ONE]
    nh, nx, ndisc = SZ[:, P_HAND, A_ONE].sum(1), SZ[:, Z_EXH, A_ONE], SZ[:, Z_DISC, A_ONE]
    k1 = np.minimum(hsz, nd)
    k2 = np.minimum(hsz - k1, n2)
    types = [A_BLK, A_ATK, A_SKL, A_POW, A_BAD]
    p0 = (hyp0(np.rint(nd)[:, None], np.rint(S_DRAW[:, types]), np.rint(k1)[:, None])
          * hyp0(np.rint(n2)[:, None], np.rint(S_RESH[:, types]), np.rint(k2)[:, None]))
    out[:, 0:5] = (1.0 - p0) * (hsz > 0)[:, None]
    vals = [A_BLKV, A_DMG, A_PCOST]
    e = k1[:, None] * S_DRAW[:, vals] / np.maximum(nd, 1.0)[:, None] + k2[:, None] * S_RESH[:, vals] / np.maximum(n2, 1.0)[:, None]
    e_blk, e_dmg, e_cost = e[:, 0], e[:, 1], e[:, 2]
    out[:, 5] = np.log1p(e_blk) / 4
    out[:, 6] = np.log1p(e_dmg) / 4
    out[:, 7] = e_cost / 5
    # 전역 기록: 22 = 형식 29의 다음 턴 시작 에너지, 없으면 7 = 에너지 상한; 11 = 포션 칸 수
    g_of = np.full(N, -1, np.int64); g_of[step_t[glob_tok]] = glob_tok
    gf = np.where((g_of >= 0)[:, None], tf[np.maximum(g_of, 0)][:, (7, 11, 22)] if len(tf) else 0.0, 0.0)
    energy = np.where(gf[:, 2] > 0, gf[:, 2], gf[:, 0])
    out[:, 8] = e_cost / np.maximum(energy, 1.0)
    maxhp = np.maximum(h[:, 9], 1).astype(np.float64)
    hp_frac = np.minimum(np.maximum(h[:, 8] / maxhp, 0.0), 1.0)
    # 적 의도(생물 8 = 총 피해, 3 = 생존)와 행동 예고(행동 기록 0 = 몇 번째 수, 1 = 확률, 6 = 현재 상태 총 피해)
    en = np.flatnonzero(kind == TokenKind.CREATURE)
    ef = tf.take(en, 0)
    ek = (zone[en] == Zone.ENEMY) & (ef[:, 3] > 0)
    inc_now = _seg_sum(step_t[en[ek]], np.maximum(ef[ek, 8], 0.0), N) * in_combat
    mv = np.flatnonzero(kind == TokenKind.MOVE)
    mf = tf.take(mv, 0)
    mk = np.rint(mf[:, 0]) == 1
    inc_next = _seg_sum(step_t[mv[mk]], np.minimum(np.maximum(mf[mk, 1], 0.0), 1.0) * np.maximum(mf[mk, 6], 0.0), N) * in_combat
    out[:, 9] = inc_now / maxhp
    out[:, 10] = inc_next / maxhp
    out[:, 11] = (inc_next - e_blk) / maxhp
    out[:, 12] = (hsz > nd) * in_combat
    out[:, 13] = nd / np.maximum(hsz, 1.0) / 5 * in_combat
    tot = np.maximum(nd + ndisc + nh + nx, 1.0)
    out[:, 14:18] = np.stack([nd, ndisc, nh, nx], -1) / tot[:, None] * in_combat[:, None]
    out[:, 18] = hsz / 10
    out[:, 19] = in_combat

    # ---- 보스 페이스(헤더 16·17 = 이번 막 보스·둘째 보스, 24 = 이번 막에서 이긴 보스 수)
    po = np.flatnonzero(kind == TokenKind.POTION)
    po = po[(zone[po] != Zone.OFFER) & (tf[po, 0] >= 0)]
    pot_frac = np.minimum(np.bincount(step_t[po], minlength=N) / np.maximum(gf[:, 1], 1.0), 1.0)
    final_act = h[:, 17] > 0
    boss1 = (final_act & (h[:, 24] == 0)).astype(np.float64)
    boss2 = (final_act & (h[:, 24] >= 1)).astype(np.float64)
    act_prog = np.minimum(np.maximum((h[:, 7] - ACT_FLOORS * h[:, 6]) / ACT_FLOORS, 0.0), 1.0)
    out[:, 20:26] = np.stack([boss1 * hp_frac, boss1 * pot_frac, boss2 * hp_frac, boss2 * pot_frac,
                              act_prog * hp_frac, act_prog * pot_frac], -1)

    # ---- 덱 곡선: 덱 기록(局外)이 있으면 그것, 없으면 전투 더미 전부
    use_deck = S_DECK[:, A_ONE] > 0
    SD = np.where(use_deck[:, None], S_DECK, S_CPILE)           # [N, A]
    dk = np.where(use_deck[cs], zc == Z_DECK, _IS_CPILE[zc])
    D = SD[:, A_ONE]
    Di = np.rint(D)
    n5 = np.minimum(Di, OOC_HAND)
    p0d = hyp0(Di[:, None], np.rint(SD[:, [A_BLK, A_ATK, A_JUNK]]), n5[:, None])
    p1j = hyp1(Di, np.rint(SD[:, A_JUNK]), n5)
    has = D > 0
    out[:, 26] = np.where(has, p0d[:, 0], 0.0)
    out[:, 27] = np.where(has, p0d[:, 1], 0.0)
    out[:, 28] = np.where(has, 1.0 - p0d[:, 2] - p1j, 0.0)
    out[:, 29] = D / (10.0 + h[:, 7] / 2.0)
    out[:, 30] = SD[:, A_UPG] / np.maximum(D, 1.0)
    avg_cost = SD[:, A_PCOST] / np.maximum(SD[:, A_PLAY], 1.0)
    out[:, 31] = avg_cost / 3

    g = out[step_t[glob_tok]]
    g[~np.isfinite(g)] = 0.0
    glob_dc = np.minimum(np.maximum(g, _LO), _HI).astype(np.float32)        # 열별 범위(_LO, _HI)로 한 번에 자른다
    cand_dc = _cand(r, step_t, ci, cs, cid, ctyp, rar_t, cost, unplayable, dk, D, avg_cost, upg, N)
    return glob_dc, cand_dc


def _cand(r, step_t, ci, cs, cid, ctyp, rar_t, cost, unplayable, dk, D, avg_cost, upg, N) -> np.ndarray:
    """局外 결정에서 기록 A가 카드인 후보의 덱 맥락(사본 수·유형 비율·비용 차·희귀도)."""
    C = len(r.cand_ints)
    out = np.zeros((C, CAND_DC), np.float32)
    if not C or not len(ci):
        return out
    sc = np.repeat(np.arange(N), np.diff(r.cand_off))
    a = r.cand_ints[:, 1].astype(np.int64)
    rows = np.flatnonzero((r.header[sc, 11] == 0) & (a >= 0))         # 전투 밖 결정에서 기록 A가 있는 후보
    if not len(rows):
        return out
    st = sc[rows]
    a = a[rows]
    tok = r.tok_off[st] + a
    j = np.minimum(np.searchsorted(ci, tok), len(ci) - 1)               # 카드 기록 번호(ci 는 오름차순)
    hit = (a < np.diff(r.tok_off)[st]) & (ci[j] == tok)
    rows, j = rows[hit], j[hit]
    if not len(rows):
        return out
    # 덱 카드의 (단계, ID) 키별 사본 수: 정렬한 키에서 searchsorted 두 번(같은 키 구간의 길이)
    dk_idx = np.flatnonzero(dk)
    V = int(cid.max(initial=0)) + 1
    kd = cs[dk_idx] * V + cid[dk_idx]
    ku = np.sort(kd[upg[dk_idx] > 0]); kd = np.sort(kd)
    key_c = cs[j] * V + cid[j]
    tot = (np.searchsorted(kd, key_c, "right") - np.searchsorted(kd, key_c, "left")).astype(np.float64)
    nup = (np.searchsorted(ku, key_c, "right") - np.searchsorted(ku, key_c, "left")).astype(np.float64)
    self_in = dk[j].astype(np.float64)                           # 후보 카드가 덱 기록 자신이면 사본에서 뺀다
    tot = tot - self_in
    nup = nup - self_in * (upg[j] > 0)
    # (단계, 유형)별 장수
    t_cnt = np.bincount(cs[dk_idx] * 8 + ctyp[dk_idx], minlength=N * 8).astype(np.float64)
    same = t_cnt[cs[j] * 8 + ctyp[j]] - self_in
    Dj = np.maximum(D[cs[j]] - self_in, 1.0)
    v = np.empty((len(rows), CAND_DC))
    v[:, 0] = (tot - nup) / 5
    v[:, 1] = nup / 5
    v[:, 2] = tot / 5
    v[:, 3] = np.where(ctyp[j] > 0, same / Dj, 0.0)
    v[:, 4] = np.where(unplayable[j], 0.0, (cost[j] - avg_cost[cs[j]]) / 3)
    v[:, 5] = rar_t[cid[j]]
    v[:, 6] = ctyp[j] == T_POWER
    v[:, 7] = 1.0
    out[rows] = np.minimum(np.maximum(v, _CLO), _CHI)
    return out


class DomainCalcProj(nn.Module):
    """glob_dc → d, cand_dc → d. 편향 없는 0 초기화 사영(Linear 모듈이라 optim_setup.MUON_DENY_PREFIX 의 "dc." 로 Muon 에서 뺀다).
    0 초기화라 켜고 막 올린 순간 모든 출력이 domain_calc=False 와 같고, 기울기는 입력 특징 × 상류 기울기로 곧바로 흐른다.
    생성 중에는 CPU 난수 상태를 보존한다(Linear 기본 초기화가 난수를 써도 바깥 난수열이 꺼진 설정과 같다)."""

    def __init__(self, d: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.glob = nn.Linear(GLOB_DC, d, bias=False)
            self.cand = nn.Linear(CAND_DC, d, bias=False)
        nn.init.zeros_(self.glob.weight)
        nn.init.zeros_(self.cand.weight)

    @staticmethod
    def _need(b: dict, key: str) -> torch.Tensor:
        x = b.get(key)
        if x is None:
            raise RuntimeError(f"domain_calc 망에는 {key} 가 있는 배치가 필요합니다(features.collate_ragged(domain_calc=True) 또는 features.DOMAIN_CALC)")
        return x

    def glob_add(self, b: dict, dtype: torch.dtype) -> torch.Tensor:
        """[G, d]: 전역 기록 임베딩에 더할 양(b["glob_tok"] 순서)."""
        return self.glob(self._need(b, "glob_dc").to(self.glob.weight.dtype)).to(dtype)

    def cand_add(self, b: dict, act: torch.Tensor) -> torch.Tensor:
        """[C, d]: 후보 행동 임베딩에 더할 양."""
        return self.cand(self._need(b, "cand_dc").to(self.cand.weight.dtype)).to(act.dtype)
