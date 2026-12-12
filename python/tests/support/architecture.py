"""v4_a1_arch 공용 테스트 도구."""
from __future__ import annotations

import numpy as np
import torch


from sts2env.protocol import ActionKind, DecisionKind, Obs, TokenKind, Zone, CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_PRIV  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from tests.support.frames import _tok, card, make_obs, play, END  # noqa: E402
from tests.support.models import deck_only_frame, mixed_obs, no_cand_frame, one_cand_frame, packed_cpu, randomize_zero, select_frame, varied_frame  # noqa: F401
MODE_COMBAT, MODE_RUN = 0, 1

# run9_v3 의 모델 설정(실물: d=256, 8층, 22,832,436 파라미터; 경량화 보고서 1.1절과 정확히 일치)
RUN9 = dict(n_zones=19, content_enchant=True, content_upgrade=True, obs_v16=True, obs_v17=True, obs_v18=True, obs_v19=True, obs_v26=True,
            obs_v27=True, future_content=True, value_hl=True, combat_aux=True, future_head=True, public_value_head=True, public_value_hl=True,
            unified_cand=True, cand_attn=True, cand_attn_cross=False, cand_edge_bias=True, cand_zero_sum=True)
SMALL = dict(d=32, heads=2, layers=4)
XM = dict(xmem_attn=True, xmem_layers=(1, 3))       # 4층 소형 망에서 "1·3층 뒤"(실물 8층은 기본 (1, 3, 5, 7))
A1 = dict(XM, typed_stem=True, shared_id_emb=True, survival_head=True, pub_val_stop_grad=False)


# ---------------------------------------------------------------- 프레임·배치·망

def rich_combat_frame(seed=0):
    """메모리 역할이 모두 나오는 전투 프레임: 손패·뽑을·버린·소멸 더미 카드, 유물, 적 파워, 적 행동 예고 2단계, 플레이어 전투 계수(하위 유형 0, 4),
    카드에 붙은 고난(능력 종류). 후보는 출격 3개 + 턴 종료."""
    rng = np.random.default_rng(seed)
    toks = [_tok(TokenKind.GLOBAL, 0, Zone.NONE, f0=1.0, f1=20.0, f3=120.0, f4=55.0, f5=80.0, f6=3.0, f7=3.0, f9=2.0, f12=14.0),
            _tok(TokenKind.CREATURE, 7, Zone.ALLY, f0=55.0, f1=80.0, f2=5.0, f5=1.0, f16=3.0, f17=12.0),
            _tok(TokenKind.CREATURE, 300, Zone.ENEMY, 0, 0, f0=40.0, f1=60.0, f3=1.0, f6=9.0, f7=2.0, f8=18.0),
            _tok(TokenKind.CREATURE, 301, Zone.ENEMY, 0, 1, f0=22.0, f1=30.0, f3=1.0, f6=5.0, f7=1.0, f8=5.0)]
    hand = []
    for i in range(4):
        hand.append(len(toks)); toks.append(_tok(TokenKind.CARD, 101 + i % 3, Zone.HAND, -1, 0, f0=float(i % 3), f4=1.0, f5=6.0 + i, f16=6.0 + i))
    for z, n in ((Zone.DRAW, 5 + seed % 3), (Zone.DISCARD, 3), (Zone.EXHAUST, 1)):
        for i in range(n):
            toks.append(_tok(TokenKind.CARD, 101 + int(rng.integers(0, 4)), z, -1, 0, f0=1.0, f5=float(rng.integers(0, 9))))
    for i in range(3):
        toks.append(_tok(TokenKind.RELIC, 500 + i, Zone.ALLY, -1, 0, f0=float(i)))
    toks.append(_tok(TokenKind.POWER, 600, Zone.NONE, 2, 0, f0=2.0, f1=1.0))      # 적 0의 파워
    toks.append(_tok(TokenKind.POWER, 601, Zone.NONE, 1, 0, f0=3.0))              # 플레이어 파워
    toks.append(_tok(TokenKind.POWER, 602, Zone.NONE, hand[0], 0, f0=1.0))        # 카드에 붙은 고난
    toks.append(_tok(TokenKind.MOVE, 700, Zone.NONE, 2, 0, f0=0.0, f1=1.0, f6=18.0))
    toks.append(_tok(TokenKind.MOVE, 701, Zone.NONE, 2, 0, f0=1.0, f1=0.5, f6=9.0))
    toks.append(_tok(TokenKind.MOVE, 702, Zone.NONE, 3, 0, f0=0.0, f1=1.0, f6=5.0))
    toks.append(_tok(TokenKind.COMBAT_STAT, 0, Zone.NONE, 1, 0, f0=0.0, f1=2.0, f5=2.0))
    toks.append(_tok(TokenKind.COMBAT_STAT, 0, Zone.NONE, 1, 0, f0=4.0, f1=3.0, f2=1.0))
    ti = np.stack([t[0] for t in toks]); tf = np.stack([t[1] for t in toks])
    cands = [(ActionKind.PLAY_CARD, hand[i], 2, 101 + i % 3, {4: 6.0 + i, 5: 1.0, 6: 6.0 + i, 8: float(i), 10: 12.0 - i, 11: 43.0 + i, 12: float(i == 2)})
             for i in range(3)] + [(ActionKind.END_TURN, -1, -1, 0, {10: 12.0, 11: 43.0})]
    ci = np.zeros((len(cands), CAND_INTS), np.int32); cf = np.zeros((len(cands), CAND_FEATS), np.float32)
    for k, (act, a, b, key, cfe) in enumerate(cands):
        ci[k] = [act, a, b, key, 0]
        for col, v in cfe.items():
            cf[k, col] = v
    h = np.zeros(HEADER_INTS, np.int32)
    h[0] = 29; h[1] = int(DecisionKind.COMBAT); h[2] = len(ti); h[3] = len(ci); h[6] = 1; h[7] = 20; h[8] = 55; h[9] = 80; h[10] = 120; h[11] = 1
    h[16] = 900; h[17] = 901
    return Obs(h, ti, tf, np.zeros((len(ti), TOK_PRIV), np.float32), ci, cf)


def bare_frame():
    """메모리가 비는 전투 프레임: 전역·생물·손패 1장뿐(더미·유물·파워·예고 없음)."""
    return make_obs([card()], [play(0), END])


def v4_obs():
    """전투·비전투(局外 선택, 덱 전용 단계) 혼합 + 메모리가 빈 행(bare, no_cand, one_cand) + 메모리가 많은 행."""
    obs, modes = mixed_obs()
    obs = obs + [rich_combat_frame(0), bare_frame(), deck_only_frame(), rich_combat_frame(1)]
    modes = np.concatenate([modes, [MODE_RUN, MODE_COMBAT, MODE_RUN, MODE_COMBAT]])
    return obs, modes


def batch(obs, modes, xmem=True, **kw):
    return collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), xmem=xmem, **kw).to("cpu")


def net_of(seed=0, randomize=True, **kw) -> PolicyValueNet:
    torch.manual_seed(seed)
    net = PolicyValueNet(ModelConfig(**{**SMALL, **RUN9, **kw})).eval()
    if randomize:
        randomize_zero(net, seed)       # 0으로 초기화된 층(ca_out, fh_res 등)도 값을 줘서 모든 경로를 덮는다
    return net


# ---------------------------------------------------------------- 3. run9_v3 교사 → A1 학생 교차 아키텍처 KL

def _blob(net):
    return {"state": net.state_dict(), "config": {"model": vars(net.cfg)}, "content_names": list(net.content_names), "version": 3800}
