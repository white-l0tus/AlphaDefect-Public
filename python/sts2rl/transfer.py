"""새 학습에서만 사용하는 캐릭터 간 가중치 이식."""
import math
from pathlib import Path

import torch

from .catalog import Catalog
from .content import remap_columns
from .model_state import _VOCAB_TABLES, expand_tactical_state


def exclusive_ids(catalog: Catalog, character: str) -> list[int]:
    """단일 풀과 복수 풀 표기를 모두 확인한다. 공유 풀에 속한 항목은 제외한다."""
    ids = []
    for category in ("CARD", "RELIC", "POTION"):
        for entity in catalog.of(category):
            pools = set(entity.get("pools", []))
            if entity.get("pool"):
                pools.add(entity["pool"])
            if pools != {f"{character}_{category}_POOL"}:
                continue
            i = entity["id"]
            if not 2 <= i < len(catalog.vocab) or catalog.vocab[i] != entity["key"]:
                raise ValueError(f"catalog/vocab ID 불일치 {entity['key']} ({i})")
            ids.append(i)
    if not ids:
        raise ValueError(f"{character} 전용 ID 없음")
    return sorted(ids)


@torch.no_grad()
def init_weights(net, cfg):
    """학습 상태는 반환하지 않는다. v5 헤드는 통째로 없는 경우에만 새로 만든 값을 허용한다."""
    if cfg.init_zero_char_emb and getattr(cfg, "slot_mix", None):
        raise ValueError("slot_mix와 init_zero_char_emb를 함께 사용할 수 없습니다")
    path = Path(cfg.init_weights_from).expanduser()
    blob = torch.load(path, map_location="cpu", weights_only=True)
    key = next((k for k in ("ema", "model", "state") if blob.get(k)), None)
    if key is None:
        raise ValueError(f"{path}에 ema/model/state 없음")
    state = dict(blob[key])
    target = net.state_dict()
    # 학습기가 저장한 EMA에는 hl_beta 같은 비학습 버퍼가 없다.
    if key == "ema" and "hl_beta" in target and "hl_beta" not in state:
        state["hl_beta"] = blob.get("state", {}).get("hl_beta", target["hl_beta"])

    proj = "content_proj.weight"
    names = tuple(blob.get("content_names") or ())
    if proj not in state or state[proj].ndim != 2:
        raise ValueError("content_proj.weight 누락 또는 차원 오류")
    if names:
        if len(set(names)) != len(names) or state[proj].shape[1] != len(names) or not set(names) <= set(net.content_names):
            raise ValueError("content_names 중복, 누락 또는 사영 너비 불일치")
        if names != net.content_names:
            state[proj], matched = remap_columns(state[proj], names, net.content_names)
            print(f"콘텐츠 사전 {matched}열 이식, 새 열 {len(net.content_names) - matched}개 0 초기화", flush=True)
    elif state[proj].shape != target[proj].shape or blob.get("catalog_version", cfg.game_version) != cfg.game_version:
        raise ValueError("콘텐츠 사전 변경 시 content_names 필요")

    heads = {}
    old = blob.get("config", {}).get("model", {})
    for head, flag in (("surv_head", "survival_head"), ("value_aux_v5", "combat_aux_v5"), ("cand_room", "cand_room_head"),
                       ("hp_dist_head", "combat_hp_dist"), ("cx", "char_adapter")):
        keys = {k for k in target if k.startswith(head + ".")}
        if not keys:
            continue
        if keys.isdisjoint(state) and not old.get(flag):
            heads[head] = "신규"
            state.update({k: target[k] for k in keys})
        else:
            heads[head] = "이식"
    surv_m_keys = {k for k in target if k.startswith("surv_head_m.")}
    if surv_m_keys:
        if surv_m_keys.isdisjoint(state):
            heads["surv_head_m"] = "surv_head에서 복제"
            for k in surv_m_keys:
                src_k = "surv_head." + k[len("surv_head_m."):]
                state[k] = state[src_k].clone() if src_k in state else target[k]
        else:
            heads["surv_head_m"] = "이식"
    expand_tactical_state(state, target)
    net.load_state_dict(state, strict=True)
    if heads.get("surv_head") == "이식" and net.cfg.survival_mode == "hazard" and old and old.get("survival_mode", "softmax") == "softmax":
        from .model import reset_hazard
        reset_hazard(net)
        heads["surv_head"] = "이식 후 hazard 행 초기화"
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError(f"{path}에 비유한 가중치")
    print(f"가중치 이식 {path} [{key}] {len(blob[key])}개, v5 {heads}", flush=True)

    if cfg.init_zero_char_emb:
        catalog = Catalog(cfg.game_version)
        ids = exclusive_ids(catalog, cfg.character)
        tables = [k for k in _VOCAB_TABLES if k in target]
        for name in tables:
            table = target[name]
            if ids[-1] >= table.size(0):
                raise ValueError(f"{name} 행 범위 초과 {ids[-1]}")
            table.index_fill_(0, torch.tensor(ids, device=table.device), 0)
        sample = [(i, catalog.vocab[i]) for i in ids[:5]]
        print(f"{cfg.character} 전용 ID {len(ids)}개, {tables} 총 {len(ids) * len(tables)}행 0 초기화, 예시 {sample}", flush=True)


@torch.no_grad()
def build_merged_init_checkpoint(base_ckpt, other_ckpt, base_char, other_char, alpha=0.5,
                                 target_catalog_version="v0.115.0", target_tactical_calc=2,
                                 base_weights="auto", other_weights="sf_x"):
    """두 전문가의 공유 가중치만 보간하고 전용 ID와 캐릭터 행은 원본에서 이식한다."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha는 0 이상 1 이하입니다")
    return build_multi_expert_init_checkpoint(
        {base_char: base_ckpt, other_char: other_ckpt}, {base_char: 1 - alpha, other_char: alpha},
        weight_keys={base_char: base_weights, other_char: other_weights},
        target_catalog_version=target_catalog_version, target_tactical_calc=target_tactical_calc,
        target_obs_format=None)


@torch.no_grad()
def build_multi_expert_init_checkpoint(experts, weights, *, weight_keys=None, zero_chars=(),
                                       target_catalog_version="v0.115.0", target_tactical_calc=2,
                                       target_obs_format=28):
    """캐릭터별 체크포인트와 상대 비중을 받는다. 풀 체크포인트의 변형은 weight_keys에 명시한다."""
    from sts2eval.policy import select_weights
    from .content import with_catalog
    from .model import ModelConfig, PolicyValueNet

    weight_keys = weight_keys or {}
    if len(experts) < 2 or experts.keys() != weights.keys() or not weight_keys.keys() <= experts.keys():
        raise ValueError("두 명 이상의 전문가와 일치하는 가중치가 필요합니다")
    chars = [c.upper() for c in experts]
    zero = [c.upper() for c in zero_chars]
    if len(set(chars + zero)) != len(chars + zero):
        raise ValueError("전문가와 0 초기화 캐릭터 중복")
    total = sum(weights.values())
    if not math.isfinite(total) or total <= 0 or any(w < 0 for w in weights.values()):
        raise ValueError("가중치는 유한한 음이 아닌 값이고 합은 양수여야 합니다")
    fractions = [weights[c] / total for c in experts]
    catalog = Catalog(target_catalog_version)
    rows = {c: exclusive_ids(catalog, c) + [catalog.vocab.index(f"CHARACTER.{c}")] for c in chars + zero}
    if len(set().union(*rows.values())) != sum(map(len, rows.values())):
        raise ValueError("전문가 전용 행 중복")

    def read(source):
        return source if isinstance(source, dict) else torch.load(source, map_location="cpu", weights_only=True)

    base = read(next(iter(experts.values())))
    cfg = dict(base["config"], character=chars[0], game_version=target_catalog_version,
               model=dict(base["config"]["model"], tactical_calc=target_tactical_calc))
    for key in ("init_weights_from", "init_zero_char_emb", "anchor_ckpts", "combat_anchor_ckpt", "slot_mix"):
        cfg.pop(key, None)
    if target_obs_format is not None:
        cfg["obs_format"] = target_obs_format
    net = with_catalog(PolicyValueNet(ModelConfig(**cfg["model"])), target_catalog_version)
    target = net.state_dict()

    def aligned(blob, weights):
        _, selected = select_weights(blob, weights)
        state = dict(selected)
        proj = "content_proj.weight"
        names = tuple(blob.get("content_names") or ())
        if names:
            if len(set(names)) != len(names) or len(names) != state[proj].shape[1]:
                raise ValueError("content_names 중복 또는 사영 너비 불일치")
            state[proj], _ = remap_columns(state[proj], names, net.content_names)
        elif blob.get("catalog_version", blob["config"].get("game_version")) != target_catalog_version:
            raise ValueError("카탈로그 변경 시 content_names 필요")
        expand_tactical_state(state, target)
        net.load_state_dict(state, strict=True)
        return state

    sources = [aligned(base if i == 0 else read(path), weight_keys.get(c, "auto"))
               for i, (c, path) in enumerate(experts.items())]
    merged = {}
    for name, a in sources[0].items():
        if not torch.is_floating_point(a):
            if any(not torch.equal(a, source[name]) for source in sources[1:]):
                raise ValueError(f"비실수 버퍼 불일치 {name}")
            merged[name] = a.clone()
        elif len(sources) == 2:
            # Gate 1 보간의 부동소수점 연산 순서를 보존한다.
            merged[name] = a + fractions[1] * (sources[1][name] - a)
        else:
            merged[name] = sum(w * source[name] for w, source in zip(fractions, sources))

    for name in _VOCAB_TABLES:
        if name not in merged:
            continue
        for char, source in zip(chars, sources):
            ids = rows[char]
            merged[name][ids] = source[name][ids]
        for char in zero:
            merged[name][rows[char]] = 0
    if not all(torch.isfinite(t).all() for t in merged.values()):
        raise ValueError("병합 결과에 비유한 가중치")
    return dict(state=merged, config=cfg, catalog_version=target_catalog_version, content_names=list(net.content_names),
                vocab_n=catalog.vocab_size, obs_format=target_obs_format or base.get("obs_format") or cfg.get("obs_format") or 27, version=0)
