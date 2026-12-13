"""새 학습에서만 사용하는 캐릭터 간 가중치 이식."""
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
    for head, flag in (("surv_head", "survival_head"), ("value_aux_v5", "combat_aux_v5"), ("cand_room", "cand_room_head")):
        keys = {k for k in target if k.startswith(head + ".")}
        if not keys:
            continue
        if keys.isdisjoint(state) and not old.get(flag):
            heads[head] = "신규"
            state.update({k: target[k] for k in keys})
        else:
            heads[head] = "이식"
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
    from sts2eval.policy import select_weights
    from .content import with_catalog
    from .model import ModelConfig, PolicyValueNet

    if not 0 <= alpha <= 1:
        raise ValueError("alpha는 0 이상 1 이하입니다")
    catalog = Catalog(target_catalog_version)
    base_char, other_char = base_char.upper(), other_char.upper()
    rows = [exclusive_ids(catalog, c) + [catalog.vocab.index(f"CHARACTER.{c}")] for c in (base_char, other_char)]
    if set(rows[0]).intersection(rows[1]):
        raise ValueError("전문가 전용 행 중복")

    def read(source):
        return source if isinstance(source, dict) else torch.load(source, map_location="cpu", weights_only=True)

    base = read(base_ckpt)
    cfg = dict(base["config"], character=base_char, game_version=target_catalog_version,
               model=dict(base["config"]["model"], tactical_calc=target_tactical_calc))
    for key in ("init_weights_from", "init_zero_char_emb", "anchor_ckpts", "combat_anchor_ckpt", "slot_mix"):
        cfg.pop(key, None)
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

    left = aligned(base, base_weights)
    right = aligned(read(other_ckpt), other_weights)
    merged = {}
    for name, a in left.items():
        b = right[name]
        if torch.is_floating_point(a):
            merged[name] = a + alpha * (b - a)
        elif torch.equal(a, b):
            merged[name] = a.clone()
        else:
            raise ValueError(f"비실수 버퍼 불일치 {name}")
    for name in ("sid_emb.weight", "fut_emb.weight"):
        for ids, source in zip(rows, (left, right)):
            merged[name][ids] = source[name][ids]
    if not all(torch.isfinite(t).all() for t in merged.values()):
        raise ValueError("병합 결과에 비유한 가중치")
    return dict(state=merged, config=cfg, catalog_version=target_catalog_version, content_names=list(net.content_names),
                vocab_n=catalog.vocab_size, obs_format=base.get("obs_format") or cfg.get("obs_format") or 27, version=0)
