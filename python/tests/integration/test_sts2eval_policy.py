"""sts2eval 절편 1A(계약·단일 로더·PolicyRunner·정밀도)와 레거시 가드 2건(W1-7)의 Fast Gate.

  PYTHONPATH=python pytest -q python/tests/integration/test_sts2eval_policy.py

설계서: research_notes/fable_eval_bridge_refactor_design_20261207.md §4.2·§4.3·§6.1·§6.4.
- G1-a 로더 동치: load_policy의 state_dict를 ability_test.load_net·직접 키 선택과 비트 비교(합성 체크포인트 4종 + 선택적 실제 체크포인트)
- G1-b 전방 동치(CPU): PolicyRunner(fp32_strict)와 기준 경로(명시 옵션 collate_ragged + net(batch))의 최대 절대 오차 0.0
- G1-e 부정 대조: 사유 없는 계약 변경, 경로 요약 없는 지도 프레임, 중복 제거 불일치, 모드 없는 런 프레임, bf16 격자 값, 없는 가중치 변형
  (일곱 번째 "없는 dotnet"은 절편 1B의 sts2env/runtime.py 소관이라 그 테스트(G1-f)에서 다룬다)
- W1-7: collate_ragged 진입부의 런 전용 결정 검사, PolicyValueNet.forward·_encode_checked의 action_dedup 대조
선택적 실제 체크포인트: STS2_EVAL_REAL_INFER(추론용 .pt), STS2_EVAL_REAL_FULL(전체 latest.pt). 없으면 알려진 백업 경로를 쓰고, 그것도 없으면 건너뛴다.
"""
from __future__ import annotations
import importlib.util
import subprocess
import sys

import numpy as np
import pytest
import torch

from tests.support.checkpoints import (  # noqa: F401
    KC,
    KR,
    ROOT,
    VOCAB,
    _ability_test,
    assert_same_state,
    ckpt,
    combat_frame,
    direct_net,
    map_frame,
    mixed,
    room_frame,
    select_frame,
    small_net,
    write_ckpt,
)

from sts2env.protocol import DecisionKind  # noqa: E402
from sts2eval import (LoadError, PolicyRunner, Precision, PrecisionError, load_policy)
from sts2rl import features  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402


# ================================================================ G1-a 로더 동치

@pytest.mark.integration
@pytest.mark.parametrize("vocab_n", [VOCAB, VOCAB - 40])
def test_g1a_infer_file_matches_ability_test(ckpt, vocab_n):
    p = ckpt(vocab_n=vocab_n)
    lp = load_policy(p)
    ref, _ = _ability_test().load_net(str(p))
    assert_same_state(lp.net, ref)
    assert lp.provenance["file_kind"] == "infer" and lp.provenance["weights"] == "state"
    assert lp.provenance["vocab_unk_rows"] >= 0 and len(lp.provenance["sha256"]) == 64
    assert lp.net.action_dedup == lp.contract.dedup == "off" and not lp.net.training


@pytest.mark.integration
@pytest.mark.parametrize("w", ["ema", "sf_x", "state"])
def test_g1a_full_checkpoint_variants_match_direct_selection(tmp_path, w):
    p = tmp_path / "latest.pt"
    blob = write_ckpt(p, small_net(value_hl=True), kind="full", vocab_n=VOCAB - 10)
    lp = load_policy(p, weights=w)
    # 직접 선택: ema는 train.build_teacher처럼 state 위에 덮어쓴다
    sel = {"ema": {**blob["state"], **blob["ema"]}, "sf_x": blob["sf_x"], "state": blob["state"]}[w]
    assert_same_state(lp.net, direct_net(blob, sel))
    assert lp.provenance["weights"] == w and lp.provenance["file_kind"] == "full"


@pytest.mark.integration
def test_g1a_variants_are_distinct_and_digests_differ(tmp_path):
    p = tmp_path / "latest.pt"
    write_ckpt(p, small_net(), kind="full")
    digs = {w: load_policy(p, weights=w).provenance["tensor_digest"] for w in ("ema", "sf_x", "state")}
    assert len(set(digs.values())) == 3


@pytest.mark.integration
@pytest.mark.parametrize("w", ["ema_state", "state"])
def test_g1a_actor_file(tmp_path, w):
    p = tmp_path / "weights.pt"
    blob = write_ckpt(p, small_net(), kind="actor")
    assert_same_state(load_policy(p, weights=w).net, direct_net(blob, blob[w]))


# ================================================================ G1-b 전방 동치(CPU 비트 동일)

NET_CASES = [
    ({}, {}),
    ({"public_value_head": True}, {}),
    ({"macro_attend": True}, {}),
    ({"value_hl": True, "combat_aux": True}, {"action_dedup": True, "action_dedup_scope": "all"}),
    ({"public_value_head": True, "value_hl": True, "public_value_hl": True, "survival_head": True}, {"action_dedup": True, "action_dedup_scope": "ooc"}),
    ({"xmem_attn": True, "xmem_layers": (0,)}, {}),
]


@pytest.mark.integration
@pytest.mark.parametrize("net_kw,cfg_kw", NET_CASES)
def test_g1b_forward_bitwise_vs_reference(ckpt, net_kw, cfg_kw):
    runner = PolicyRunner.from_checkpoint(ckpt(net_kw=net_kw, **cfg_kw))
    c = runner.contract
    frames, kinds = mixed()
    want = tuple(sorted(c.heads))
    out = runner.forward(frames, kinds, want=want)
    b = collate_ragged(Ragged.from_obs(frames, np.array([int(k) for k in kinds])), attend=c.attend, dedup=c.dedup, xmem=c.xmem)
    with torch.no_grad():
        lg, v = runner.net(b.to("cpu"))
        _, v_priv, _, extra = runner.net.forward_all(b.to("cpu"), private_value=True)
    assert out.logits.dtype == np.float32 and out.value.dtype == np.float32
    assert np.array_equal(out.logits, lg.float().numpy()) and np.array_equal(out.value, v.float().numpy())
    assert np.array_equal(out.extras["v"], v_priv.numpy())
    for k in ("v_pub", "v_pub_hl", "surv", "aux"):
        if k in want:
            assert np.array_equal(out.extras[k], extra[k].float().numpy()), k


@pytest.mark.integration
def test_g1b_globals_do_not_matter(ckpt, monkeypatch):
    """조립 옵션은 항상 계약에서 온 명시 인자다(I-2): features 전역값을 틀리게 바꿔도 결과가 같다."""
    runner = PolicyRunner.from_checkpoint(ckpt(net_kw={"macro_attend": True}, action_dedup=True))
    frames, kinds = mixed()
    o1 = runner.forward(frames, kinds)
    monkeypatch.setattr(features, "ATTEND", False)
    monkeypatch.setattr(features, "DEDUP", "off")
    monkeypatch.setattr(features, "XMEM", True)
    o2 = runner.forward(frames, kinds)
    assert np.array_equal(o1.logits, o2.logits) and np.array_equal(o1.value, o2.value)


@pytest.mark.integration
def test_bf16_trunk_scalar_heads_off_grid(ckpt):
    """bf16_trunk: 트렁크는 bf16, 스칼라 헤드는 fp32 재계산 → 격자 가드 통과, fp32_strict와 가깝다(CPU autocast)."""
    p = ckpt(net_kw={"public_value_head": True, "survival_head": True})
    strict = PolicyRunner.from_checkpoint(p)
    bf = PolicyRunner.from_checkpoint(p, precision=Precision.BF16_TRUNK)
    frames = [combat_frame(1 + i % 4) for i in range(40)] + [select_frame()] * 8
    kinds = [KC] * 40 + [KR] * 8
    o_s, o_b = strict.forward(frames, kinds, want=("surv",)), bf.forward(frames, kinds, want=("v_pub", "surv"))
    assert bf._grid_next > 1                                    # 격자 검사를 실제로 했다
    assert np.isfinite(o_b.value).all() and np.abs(o_b.value - o_s.value).max() < 0.1
    assert np.array_equal(o_b.value, o_b.extras["v_pub"])


@pytest.mark.integration
def test_bf16_trunk_rejected_for_private_value_head(ckpt):
    with pytest.raises(PrecisionError):
        PolicyRunner.from_checkpoint(ckpt(), precision=Precision.BF16_TRUNK)
    bf = PolicyRunner.from_checkpoint(ckpt("p.pt", net_kw={"public_value_head": True}), precision="bf16_trunk")
    with pytest.raises(PrecisionError):
        bf.forward(*mixed(), want=("v",))


@pytest.mark.integration
def test_g1e_3_dedup_mismatch(ckpt):
    for net_kw in ({}, {"public_value_head": True}):
        lp = load_policy(ckpt(f"d{len(net_kw)}.pt", net_kw=net_kw, action_dedup=True))
        assert lp.net.action_dedup == "all"
        r = Ragged.from_obs([combat_frame()], np.array([0]))
        with torch.no_grad():
            lp.net(collate_ragged(r, dedup="all").to("cpu"))
            with pytest.raises(RuntimeError, match="action_dedup"):
                lp.net(collate_ragged(r).to("cpu"))             # dedup 생략 → 전역 기본 "off"
            with pytest.raises(RuntimeError, match="action_dedup"):
                lp.net.forward_infer(collate_ragged(r, dedup="off").to("cpu"))


@pytest.mark.integration
def test_g1e_6_missing_weight_variant(tmp_path, ckpt):
    p = tmp_path / "latest.pt"
    blob = write_ckpt(p, small_net(), kind="full")
    with pytest.raises(LoadError):
        load_policy(p)                                          # 전체 체크포인트에서 auto 거부
    del blob["sf_x"]
    torch.save(blob, p)
    with pytest.raises(LoadError):
        load_policy(p, weights="sf_x")                          # 없는 변형: 폴백 없음
    with pytest.raises(LoadError):
        load_policy(ckpt(), weights="ema")                      # 추론용 파일에 ema 없음
    a = tmp_path / "weights.pt"
    write_ckpt(a, small_net(), kind="actor")
    with pytest.raises(LoadError):
        load_policy(a)                                          # 액터 파일도 변형 명시
    q = tmp_path / "compact.pt"
    torch.save({"format": "infer_only_v1"}, q)
    with pytest.raises(LoadError):
        load_policy(q)


def _baseline_features():
    """수정 전(HEAD) features.py를 sts2rl 하위 모듈로 적재(상대 임포트 .greedy가 풀리도록)."""
    name = "sts2rl._w17_baseline_features"
    if name in sys.modules:
        return sys.modules[name]
    try:
        src = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:python/sts2rl/features.py"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    if b"def check_run_only" in src:        # 이미 커밋된 뒤: 가드 앞 커밋과 비교
        try:
            src = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "-S", "def check_run_only", "--", "python/sts2rl/features.py"],
                                 capture_output=True, check=True, text=True).stdout.strip()
            src = subprocess.run(["git", "-C", str(ROOT), "show", f"{src}~1:python/sts2rl/features.py"], capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__package__ = "sts2rl"
    sys.modules[name] = m
    exec(compile(src, "baseline_features.py", "exec"), m.__dict__)
    return m


@pytest.mark.integration
@pytest.mark.parametrize("attend,dedup,xmem", [(False, "off", False), (True, "off", False), (False, "all", True), (True, "ooc", False)])
def test_w17_collate_bitwise_unchanged(attend, dedup, xmem):
    base = _baseline_features()
    if base is None:
        pytest.skip("git으로 수정 전 features.py를 얻을 수 없다")
    frames = [combat_frame(), select_frame(), map_frame(), combat_frame(2), room_frame(DecisionKind.SHOP)] * 3
    modes = np.array([0, 1, 1, 1, 1] * 3)
    bn = collate_ragged(Ragged.from_obs(frames, modes), attend=attend, dedup=dedup, xmem=xmem)
    bb = base.collate_ragged(base.Ragged.from_obs(frames, modes), attend=attend, dedup=dedup, xmem=xmem)
    for k, v in bb.__dict__.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, getattr(bn, k)) and v.dtype == getattr(bn, k).dtype, k
        elif k == "groups":
            assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(v, bn.groups))
        else:
            assert v == getattr(bn, k), k


@pytest.mark.integration
def test_w17_model_guard_scope():
    net = small_net()
    r = Ragged.from_obs([combat_frame()], np.array([0]))
    with torch.no_grad():
        for dd in ("off", "all"):           # 속성이 없는 망(학습·수집)은 검사하지 않는다
            net(collate_ragged(r, dedup=dd).to("cpu"))
        net.action_dedup = "all"
        net.forward_all(collate_ragged(r, dedup="off").to("cpu"))      # 컴파일 경로는 건드리지 않음
        with pytest.raises(RuntimeError):
            net(collate_ragged(r, dedup="off").to("cpu"))


@pytest.mark.integration
def test_w17_infer_load_net_and_engine_override(ckpt):
    from sts2rl.infer import InferEngine, load_net
    net = load_net(str(ckpt(action_dedup=True, action_dedup_scope="ooc")))
    assert net.action_dedup == "ooc"
    r = Ragged.from_obs([combat_frame(), select_frame()], np.array([1, 1]))
    InferEngine(net).run(r)
    InferEngine(net, dedup="off").run(r)            # 명시 재정의(--no-action-dedup)는 그대로 동작
    assert net.action_dedup == "ooc"                # 재정의 뒤 원래 값으로 복원
    bare = small_net()
    InferEngine(bare, dedup="all").run(r)
    assert not hasattr(bare, "action_dedup")
    with pytest.raises(RuntimeError):               # 엔진 밖에서 조립한 배치의 불일치는 잡는다
        InferEngine(net).run_batch(collate_ragged(r, dedup="off"))
