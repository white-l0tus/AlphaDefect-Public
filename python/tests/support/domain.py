"""domain_calc 공용 테스트 도구."""
from __future__ import annotations

import numpy as np
import pytest
import torch


from sts2env.protocol import ActionKind, DecisionKind, Zone  # noqa: E402
from sts2rl import domain_calc as DC  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from tests.support.frames import card, make_obs  # noqa: E402
from tests.support.models import mixed_obs, randomize_zero  # noqa: E402
from tests.support.architecture import RUN9, SMALL, bare_frame, deck_only_frame, rich_combat_frame  # noqa: E402

MODE_COMBAT, MODE_RUN = 0, 1
OUT_KEYS = ("v_pub", "v_pub_hl", "aux", "surv", "g")


@pytest.fixture(autouse=True)
def _restore_globals():
    """PolicyValueNet 생성이 바꾸는 조립 전역값(ATTEND·XMEM·DOMAIN_CALC)을 테스트마다 되돌린다."""
    saved = FEAT.ATTEND, FEAT.XMEM, FEAT.DOMAIN_CALC
    yield
    FEAT.ATTEND, FEAT.XMEM, FEAT.DOMAIN_CALC = saved


def _ids():
    """내용 목록에서 유형이 확실한 카드 ID(공격·스킬·저주, 기본 카드 아님)."""
    typ, _rar, junk = DC.card_tables()
    pick = lambda t: int(np.flatnonzero((typ == t) & ~junk)[0]) if t not in (DC.T_CURSE,) else int(np.flatnonzero(typ == t)[0])
    return pick(DC.T_ATTACK), pick(DC.T_SKILL), pick(DC.T_CURSE)


def _combat(hand_next=5, seed=0):
    o = rich_combat_frame(seed)
    o.header[31] = o.header[33] = hand_next
    return o


def _ooc_card_frame():
    """전투 밖 카드 보상: 덱에 공격 X 3장(1장 강화)·스킬 Y 1장, 제시된 X 1장. 후보 = X 고르기, 덱의 강화된 X 고르기, 건너뛰기."""
    X, Y, _ = _ids()
    cards = [card(X, Zone.DECK, f3=1.0), card(X, Zone.DECK), card(X, Zone.DECK), card(Y, Zone.DECK, f0=2.0, f5=0.0, f6=5.0),
             card(X, Zone.OFFER)]
    cands = [(ActionKind.PICK_CARD_REWARD, ("card", 4), None, X, None), (ActionKind.SELECT_CARD, ("card", 0), None, 0, None),
             (ActionKind.CARD_REWARD_ALT, None, None, 0, None)]
    return make_obs(cards, cands, decision=DecisionKind.CARD_REWARD, in_combat=False, n_enemies=0)


def _obs():
    obs, modes = mixed_obs()
    obs = obs + [_combat(5, 0), deck_only_frame(), _ooc_card_frame(), _combat(4, 1), bare_frame()]
    return obs, np.concatenate([modes, [MODE_RUN, MODE_RUN, MODE_RUN, MODE_COMBAT, MODE_COMBAT]])


def _batch(obs, modes, dc, **kw):
    return collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), domain_calc=dc, **kw).to("cpu")


def _net(seed=0, dc=False, **kw):
    torch.manual_seed(seed)
    net = PolicyValueNet(ModelConfig(**{**SMALL, **RUN9, **kw, "domain_calc": dc})).eval()
    randomize_zero(net, seed)       # 다른 0 초기화 층도 값을 줘서 경로를 모두 덮는다(dc.* 도 여기서 값을 받는다: 0단계 비교에서는 다시 싣는다)
    return net


# ================================================================ 망: 0단계 항등·기울기

def _outs(net, b, fn="forward_all"):
    with torch.no_grad():
        if fn == "forward_all":
            lg, v, phi, ex = net.forward_all(b, private_value=True)
            return {"logits": lg, "value": v, "phi": phi, **{k: ex[k] for k in OUT_KEYS if k in ex}}
        if fn == "forward_actor":
            return dict(zip(("logits", "value", "phi"), net.forward_actor(b)))
        return dict(zip(("logits", "value"), net.forward_infer(b)))


def _assert_same(a: dict, b: dict):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), (k, float((a[k] - b[k]).nan_to_num().abs().max()))
