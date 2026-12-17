"""把一批变长观测整理成网络输入。

注意力只作用于“核心记录”：全局、生物、手牌、出牌区、供选择区、充能球、药水、地图节点、选项。
抽牌堆、弃牌堆、消耗堆、牌组、已有遗物按区域汇总；能力加到所属生物上；招式预告经单独的映射加到所属怪物上。
候选引用的记录若不在核心里（如从弃牌堆选牌），用它自身的嵌入。

记录和候选都不填充，整批首尾相接成一维；只有进注意力的核心记录按批填充为 [B, K]。
整局观测的牌组、牌堆很长，按最长一条填充会让嵌入张量大几倍，显存和算力大半耗在填充上。
汇总、能力归属、特权汇总所需的下标和权重都在这里用 numpy 预先算好。
注意力按核心记录数分组、各组只填充到组内最长：地图决策有六七十个核心记录（地图节点），其余多在十个左右，
整批按最长填充会让注意力的计算量多出好几倍。
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, DecisionKind, Obs, TokenKind, Zone

# 汇总槽：0 抽牌堆，1 弃牌堆，2 消耗堆，3 牌组，4 已有遗物，5 能力（不进汇总，加到所属生物上）
N_POOLS = 5
POOL_OF_ZONE = {Zone.DRAW: 0, Zone.DISCARD: 1, Zone.EXHAUST: 2, Zone.DECK: 3}


# 局外帧扩展注意力（决策记录 262，ModelConfig.macro_attend）：局外决策帧里牌组、已有遗物、本幕出怪池、商店里买不起的商品也作为核心记录进注意力；
# 任何帧里被候选直接引用的记录（如战斗里从弃牌堆、抽牌堆选牌）也进注意力
# （原来的汇总槽、加到全局记录的通路照旧保留），另在每个局外帧末尾合成本幕 Boss 记录（类型 BOSS_REF，词表 ID 为 Boss 遭遇，特征 0 为第几个 Boss）。
# ATTEND 为 collate_ragged 的默认值，由 PolicyValueNet 建网时按配置设好；组出的批次记下实际用的值，网络前向时核对，对不上就报错
ATTEND = False
BOSS_REF = 18

# V4-A 교차 주의 메모리(model.ModelConfig.xmem_attn): 주의 밖 토큰(汇总槽 0–4의 카드·유물, 能力·战斗计数, 招式预告)을 단계별 메모리로 내보낸다.
# XMEM은 collate_ragged의 기본값(PolicyValueNet 생성 시 설정, 교사 생성 전후로 train.build_teacher가 보존). False면 mem_* 는 None이고 배치는 기존과 같다.
XMEM = False
MEM_ROLES, MEM_OWNERS, MEM_SUBS = 8, 12, 10     # model.XM_ROLES / XM_OWNERS / XM_SUBS

# Proposal 3 도메인 계산기(model.ModelConfig.domain_calc, sts2rl/domain_calc.py): glob_dc [G, 32]·cand_dc [C, 8]을 공개 정보로 계산해 붙인다.
# DOMAIN_CALC는 collate_ragged의 기본값(PolicyValueNet 생성 시 설정, 교사 생성 전후로 ckpt_io.build_teacher가 보존). False면 두 필드는 None이고
# domain_calc 모듈을 부르지 않는다(기존 배치와 비트 단위로 같고 추가 비용 0).
DOMAIN_CALC = False

# Rust 전술 계산기(model.ModelConfig.tactical_calc, sts2rl/tactical_calc.py): Rust 어댑터가 프레임 옆에 낸 확장 블록(Obs.tac_glob [24]·tac_cand [m, 16])을
# Ragged → Batch 로 실어 나른다. TACTICAL_CALC 는 collate_ragged 의 기본값(PolicyValueNet 생성 시 설정, build_teacher 가 보존). False 면 두 필드는 None 이고
# 기존 배치와 비트 단위로 같다. True 인데 블록이 없는 Ragged 는 즉시 실패한다(조용히 0으로 채우지 않는다).
TACTICAL_CALC = False


# 动作去重（Action Deduplication，TrainConfig.action_dedup / action_dedup_scope，默认关）：观测上完全分不出的候选（sts2rl.greedy.equivalence_classes，
# 如手里四张一模一样的打击）只留下标最小的代表候选进候选打分，其余候选不进 cand_mlp、对数几率保持 −inf（概率 0），这样同一个动作只有一个
# 对数几率、一个 softmax 位置，不再因为有 k 张同样的牌而多出 ln k 的偏置。候选在本步内的序号（cand_slot）照旧是引擎的动作下标，出手不用换号。
# 记录的编码（注意力、汇总、局外帧扩展注意力里“被候选引用的记录进注意力”）照全部候选算，不受去重影响。
# 模式："off" 不去重（默认，与原来逐位相同）；"all" 全部决策；"ooc" 只在整局的局外决策（macro_rows，与 actor.is_macro 一致）；"combat" 只在其余决策。
# DEDUP 为 collate_ragged 的默认值：各进程按配置设好（set_dedup），也可在调用时显式给 dedup。组出的批次记下实际用的模式（Batch.dedup）。
DEDUP_MODES = ("off", "all", "ooc", "combat")
DEDUP = "off"


def dedup_mode(enabled: bool | None, scope: str | None = "all") -> str:
    """配置（action_dedup、action_dedup_scope）→ 组批模式；enabled 为假时一律 "off"。"""
    if not enabled:
        return "off"
    scope = scope or "all"
    if scope not in DEDUP_MODES[1:]:
        raise ValueError(f"action_dedup_scope 只能是 {DEDUP_MODES[1:]}（现在 {scope!r}）")
    return scope


def dedup_from_config(cfg: dict | None) -> str:
    """检查点里的训练配置（blob["config"]）→ 组批模式；没有这两项的旧检查点为 "off"。"""
    cfg = cfg or {}
    return dedup_mode(cfg.get("action_dedup"), cfg.get("action_dedup_scope"))


def set_dedup(mode: str) -> str:
    """设本进程 collate_ragged 的默认去重模式（采集、学习、评测进程启动时按配置调一次）。"""
    global DEDUP
    if mode not in DEDUP_MODES:
        raise ValueError(f"去重模式只能是 {DEDUP_MODES}（现在 {mode!r}）")
    DEDUP = mode
    return mode


def add_dedup_args(ap) -> None:
    """评测、搜索工具的命令行开关：--action-dedup / --no-action-dedup / --action-dedup-scope；都不给时按检查点的配置（resolve_dedup）。"""
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--action-dedup", dest="action_dedup", action="store_const", const=True, default=None,
                   help="动作去重：重复候选不打分、概率为 0（TrainConfig.action_dedup）；不给时按检查点配置")
    g.add_argument("--no-action-dedup", dest="action_dedup", action="store_const", const=False,
                   help="关掉动作去重（检查点配置里打开了也关）")
    ap.add_argument("--action-dedup-scope", default=None, choices=list(DEDUP_MODES[1:]),
                    help="动作去重的范围：all 全部、ooc 只在局外决策、combat 只在其余决策；不给时按检查点配置（没有时 all）")


def resolve_dedup(a, cfg: dict | None) -> str:
    """命令行（add_dedup_args）优先，其次检查点配置 cfg（blob["config"]）→ 组批模式。"""
    cfg = cfg or {}
    on = getattr(a, "action_dedup", None)
    on = cfg.get("action_dedup") if on is None else on
    scope = getattr(a, "action_dedup_scope", None) or cfg.get("action_dedup_scope") or "all"
    return dedup_mode(on, scope)


def dedup_rows(r: "Ragged", mode: str) -> np.ndarray | None:
    """这一批里哪些步做去重（[N] 布尔）；"off" 时返回 None。"""
    if mode == "off":
        return None
    if mode not in DEDUP_MODES:
        raise ValueError(f"去重模式只能是 {DEDUP_MODES}（现在 {mode!r}）")
    if mode == "all":
        return np.ones(len(r), bool)
    mac = macro_rows(_pad_header(r.header), r.modes())
    return mac if mode == "ooc" else ~mac


def dedup_classes(r: "Ragged", mode: str) -> np.ndarray:
    """[ΣM] 每个候选的代表候选（整批下标）；不去重的步、模式 "off" 时为自身。"""
    from .greedy import equivalence_classes_ragged
    on = dedup_rows(r, mode)
    return np.arange(len(r.cand_ints), dtype=np.int64) if on is None else equivalence_classes_ragged(r, on)


def dedup_valid(o: Obs, mode: str, macro: bool) -> np.ndarray | None:
    """单帧：去重后留下的候选（[num_actions] 布尔，代表候选为真）；这一帧不去重或没有重复候选时返回 None。macro 为 actor.is_macro(o) 且是整局模式。"""
    if mode == "off" or (mode == "ooc" and not macro) or (mode == "combat" and macro) or o.num_actions < 2:
        return None
    from .greedy import equivalence_classes
    cls = np.asarray(equivalence_classes(o))
    keep = cls == np.arange(len(cls))
    return None if keep.all() else keep


def dedup_rep(o: Obs, a: int, mode: str, macro: bool) -> int:
    """单帧：动作 a 换成它所属等价类的代表候选（这一帧不去重时原样返回）。"""
    if dedup_valid(o, mode, macro) is None:
        return int(a)
    from .greedy import equivalence_classes
    return int(equivalence_classes(o)[int(a)])


# 牌组打分用的局面视图（deck_view）的决策类型：不对应引擎的任何决策，网络用它区分“给局面打分”和“做决策”
DECK_VIEW = 13


def deck_view(o: Obs) -> Obs:
    """牌组打分的输入：只留玩家自己的状态（全局、角色、牌组、遗物、药水），去掉地图、选项、供选择的牌和候选。
    同一个局面不论停在选路线、选牌还是商店，打分的输入都一样；只在战斗之外使用。"""
    k, z = o.tok_ints[:, 0], o.tok_ints[:, 2]
    keep = ((k == TokenKind.GLOBAL) | ((k == TokenKind.CREATURE) & (z == Zone.ALLY)) | ((k == TokenKind.CARD) & (z == Zone.DECK))
            | (((k == TokenKind.RELIC) | (k == TokenKind.POTION)) & (z == Zone.ALLY)))
    ti, tf = o.tok_ints[keep].copy(), o.tok_feats[keep].copy()
    ti[:, 3] = -1
    tf[ti[:, 0] == TokenKind.GLOBAL, 14:22] = 0         # 当前房间类型、已选数量随决策而变，与局面无关（格式 29 的新列 22–29 不在其内）
    h = o.header.copy(); h[1] = DECK_VIEW; h[2] = int(keep.sum()); h[3] = 0
    tac = {} if o.tac_glob is None else dict(tac_glob=np.zeros_like(o.tac_glob), tac_cand=np.zeros((0, o.tac_cand.shape[1]), np.float32))     # 局面视图: 영 블록(valid=0)
    return Obs(h, ti, tf, o.tok_priv[keep].copy(), np.zeros((0, CAND_INTS), np.int32), np.zeros((0, CAND_FEATS), np.float32), **tac)


def token_role(kind: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """每条记录的角色：-5 整局预生成内容（特权，只进价值头），-4 出怪池（加到全局记录，不进注意力），-3 招式预告（加到所属怪物），
    -2 能力与战斗计数（加到所属生物），0..4 汇总槽，-1 核心。"""
    if kind.ndim == 1 and len(kind) >= 256 and kind.dtype.kind in "iu" and zone.dtype.kind in "iu":
        # 查表（2026-12-12）：逐项比较要扫十几遍，这里一遍；类型或区域出了表的范围（正常的帧不会）就照原来的写法
        code = kind.astype(np.int64) * _ROLE_ZONES + zone
        if int(kind.min()) >= 0 and int(kind.max()) < _ROLE_KINDS and int(zone.min()) >= 0 and int(zone.max()) < _ROLE_ZONES:
            return _role_lut().reshape(-1)[code]
    return _token_role_slow(kind, zone)


def _token_role_slow(kind: np.ndarray, zone: np.ndarray) -> np.ndarray:
    role = np.full(kind.shape, -1, dtype=np.int64)
    card = kind == TokenKind.CARD
    for z, slot in POOL_OF_ZONE.items():
        role[card & (zone == z)] = slot
    role[(kind == TokenKind.RELIC) & (zone == Zone.ALLY)] = 4
    role[(kind == TokenKind.POWER) | (kind == TokenKind.COMBAT_STAT)] = -2      # 战斗计数（版本 11）与能力一样加到所属生物
    role[kind == TokenKind.MOVE] = -3
    role[kind == TokenKind.ENCOUNTER_POOL] = -4
    role[kind == TokenKind.FUTURE_CONTENT] = -5
    role[kind == TokenKind.ORACLE] = -6         # 预知记录（决策记录 280），同样只进价值头
    return role


def fut_code(tf: np.ndarray) -> np.ndarray:
    """整局预生成内容记录（类型 17）的位置编码：特征 0 第几幕之后（0–2）、1 类别（0–4）、2 本类里的先后（0–7）、3 是否弱池位，
    合成 0 .. FUT_CODES−1 的一个编号（model.FUT_CODES = 3 × 5 × 8 × 2）。特征是原值（未压缩）。"""
    off = np.clip(np.rint(tf[:, 0]), 0, 2).astype(np.int64)
    cat = np.clip(np.rint(tf[:, 1]), 0, 4).astype(np.int64)
    order = np.clip(np.rint(tf[:, 2]), 0, 7).astype(np.int64)
    weak = (tf[:, 3] > 0.5).astype(np.int64)
    return ((off * 5 + cat) * 8 + order) * 2 + weak


def _pad_cf(cf: np.ndarray) -> np.ndarray:
    """候选特征补齐到 CAND_FEATS 列：版本 18 及以前的帧（旧采集端、留存的观测）每个候选 8 个特征，版本 19 起 12 个（决策记录 227）。"""
    return cf if cf.shape[1] >= CAND_FEATS else np.pad(cf, ((0, 0), (0, CAND_FEATS - cf.shape[1])))


def squash(x: np.ndarray) -> np.ndarray:
    """数值特征统一做符号对数压缩，避免生命值、伤害等大数值主导。"""
    # 先截到 ±1e4（R2-编码第五节：瀑布巨兽倒地时生命 999,999,999，压缩后约 20.7，正常最大约 7；只影响这类离谱的值）
    # 大的浮点数组只算非零元素（2026-12-12）：记录特征约 87% 是 0，log1p 没有向量化、整块临时数组还要缺页。0（含 −0.0）照原式得 +0.0，
    # 非零元素（含 NaN、无穷）逐个走同一个式子，结果与整块计算逐位相同；小数组、非浮点数组照原式
    if isinstance(x, np.ndarray) and x.size >= _SQUASH_SPARSE_MIN and x.dtype.kind == "f" and x.flags.c_contiguous:
        flat = x.reshape(-1)
        nz = np.flatnonzero(flat != 0)
        if 2 * len(nz) <= flat.size:
            v = flat[nz]
            out = np.zeros(x.shape, x.dtype)
            out.reshape(-1)[nz] = np.sign(v) * np.log1p(np.minimum(np.abs(v), 1e4))
            return out
    return np.sign(x) * np.log1p(np.minimum(np.abs(x), 1e4))


_SQUASH_SPARSE_MIN = 2048       # squash 只算非零元素的最小数组大小（元素个数）


# 记录角色的查表（token_role）：[类型, 区域] → 角色。类型、区域都在表内（正常的帧）时一次取值，否则照逐项比较的写法（_token_role_slow）
_ROLE_KINDS, _ROLE_ZONES = 64, 64
_ROLE_LUT: list = [None]


def _role_lut() -> np.ndarray:
    if _ROLE_LUT[0] is None:
        k, z = np.meshgrid(np.arange(_ROLE_KINDS), np.arange(_ROLE_ZONES), indexing="ij")
        _ROLE_LUT[0] = _token_role_slow(k.reshape(-1), z.reshape(-1)).reshape(_ROLE_KINDS, _ROLE_ZONES)
    return _ROLE_LUT[0]


@dataclass
class Batch:
    """B 为步数，S 为整批记录总数，C 为候选总数，K 为最大核心数，M 为最大候选数。"""
    tok_ints: np.ndarray      # [S, 5]
    tok_feats: np.ndarray     # [S, 16]（已压缩）
    pw_src: np.ndarray        # [P] 能力记录（整批下标）
    pw_dst: np.ndarray        # [P] 其所属生物（整批下标）
    mv_src: np.ndarray        # [V] 招式预告记录（整批下标）
    mv_dst: np.ndarray        # [V] 其所属怪物（整批下标）
    pool_tok: np.ndarray      # [Q] 进汇总槽的记录
    pool_dst: np.ndarray      # [Q] 汇总槽（步 × N_POOLS + 槽）
    pool_cnt: np.ndarray      # [B, N_POOLS] 各槽记录数
    core_idx: np.ndarray      # [B, K] 核心记录（整批下标，填充为 0）
    core_mask: np.ndarray     # [B, K]
    cand_ints: np.ndarray     # [C, 5]
    cand_feats: np.ndarray    # [C, 4]
    cand_step: np.ndarray     # [C] 所属步
    cand_slot: np.ndarray     # [C] 在本步候选中的序号
    cand_a: np.ndarray        # [C] 记录 A 在“上下文表示 [S] + 记录嵌入 [S]”拼接表中的位置（核心记录引用前者）；无引用为 -1
    cand_b: np.ndarray        # [C]
    has_cand: np.ndarray      # [B] 本步有候选
    draw_tok: np.ndarray      # [D] 抽牌堆里的记录（特权汇总用）
    draw_step: np.ndarray     # [D]
    draw_w: np.ndarray        # [D] 按真实位置的权重，顶部大
    draw_wsum: np.ndarray     # [B]
    decision: np.ndarray      # [B]
    mode: np.ndarray          # [B] 0 战斗课程，1 整局
    macro: np.ndarray         # [B] 整局里的局外决策（选路线、抓牌、事件、商店、休息处），用单独的策略头和价值头
    glob_tok: np.ndarray      # [G] 全局记录（整批下标）
    glob_boss: np.ndarray     # [G, 2] 其所在步的本幕 Boss、第二个 Boss（词表 ID，没有为 0）
    width: int                # M
    groups: list              # 注意力分组：[(步下标, 组内最大核心数), ...]
    # 版本 11 特权（只进价值头）：全局记录上预抽的下一场普通战、精英战，推演出的怪物下一招（招式记录特权特征 0 为 1、1 为 1）
    # 版本 14：全局记录所在步的本幕遭遇历史（头部 18–22）：普通战、精英战场数与还剩几场弱池普通战（已压缩），最近一场普通战、精英战（词表 ID）
    glob_hist: np.ndarray = None      # [G, 3]
    glob_last: np.ndarray = None      # [G, 2]
    # 版本 15：本幕已经打赢的 Boss 数、还要打的 Boss 数（头部 24、25；战斗模式的 Boss 练习按这次实际要打的场数）
    glob_stage: np.ndarray = None     # [G, 2]
    # 版本 16：出牌途中能否抽牌（头部 26）、手牌空位 / 10（头部 27）；更早的帧按能抽牌、空位按手牌张数算（决策记录 204）
    glob_draw: np.ndarray = None      # [G, 2]
    glob_shop: np.ndarray = None      # [G, 2] 版本 17：商店删牌次数 / 5、下一次删牌价格 / 300
    glob_v18: np.ndarray = None       # [G, 2] 版本 18：还没领的卡牌奖励个数 / 3、下回合名义抽牌张数 / 10
    glob_v19: np.ndarray = None       # [G, 2] 版本 19：留到下回合的手牌张数 / 10、下回合实际能进手的张数 / 10（决策记录 227）
    # 版本 16：遗物交换商换回的遗物（选项记录特征 15 的词表 ID；特征会被 squash，这里取原值另传，决策记录 205）
    gain_tok: np.ndarray = None       # [Q] 选项记录（整批下标）
    gain_id: np.ndarray = None        # [Q]
    # 版本 15：出怪池记录（整批下标）与其所在步的全局记录（整批下标）
    enc_src: np.ndarray = None        # [E]
    enc_dst: np.ndarray = None        # [E]
    priv_enc: np.ndarray = None       # [G, 2] 遭遇词表 ID
    priv_enc_step: np.ndarray = None  # [G]
    roll_tok: np.ndarray = None       # [R] 招式记录（整批下标）
    roll_step: np.ndarray = None      # [R]
    # 整局预生成内容（决策记录 259，特权，只进价值头）：类型 17 的记录（整批下标）、所在步、位置编码、按步平均的权重（1 / 这一步的记录数）
    fut_tok: np.ndarray = None        # [F]
    fut_step: np.ndarray = None       # [F]
    fut_code: np.ndarray = None       # [F]
    fut_w: np.ndarray = None          # [F]
    # 预知记录（决策记录 280，特权，只进价值头）：类型 20 的记录（整批下标）、所在步、类别 × 先后的编号、子类、按步平均的权重
    orc_tok: np.ndarray = None        # [O]
    orc_step: np.ndarray = None       # [O]
    orc_slot: np.ndarray = None       # [O]
    orc_sub: np.ndarray = None        # [O]
    orc_w: np.ndarray = None          # [O]
    attend: bool = False              # 组批时是否按局外帧扩展注意力（决策记录 262），网络前向时与 ModelConfig.macro_attend 核对
    dedup: str = "off"                # 组批时的动作去重模式（DEDUP_MODES）：不是 "off" 时重复候选不在 cand_* 里（对数几率为 −inf）
    # [C] 去重时每个代表候选的等价类大小（float32；不去重或这一批没有重复候选时为 None）。候选注意力头（model.cand_attn）据此给代表候选的键加 ln(大小)，
    # 去重与不去重时代表候选的打分相同；别的部分不读它
    cand_mult: np.ndarray = None
    ca_dense_W: int | None = None
    ca_dense_flat: np.ndarray | None = None
    # V4-A 메모리(xmem=True일 때만; 아니면 None): 메모리 토큰의 배치 내 기록 번호, 역할(0–4 汇总槽, 5 能力, 6 战斗计数, 7 招式预告),
    # 소유자 코드(0 없음, 1 플레이어, 2–9 적 생물(站位 0–7), 10 카드, 11 그 밖), 하위 코드(招式 단계 0–3, 战斗计数 하위 유형 4–8, 그 밖 9),
    # [B, mem_W] 깔개에서의 위치(단계 × mem_W + 단계 내 순번). mem_W = max(1, 단계별 메모리 수의 최댓값)
    mem_tok: np.ndarray | None = None
    mem_role: np.ndarray | None = None
    mem_owner: np.ndarray | None = None
    mem_sub: np.ndarray | None = None
    mem_flat: np.ndarray | None = None
    mem_W: int | None = None
    mem_off: np.ndarray | None = None
    mem_dest: np.ndarray | None = None
    # Proposal 3 도메인 계산기(domain_calc=True일 때만; 아니면 None): 전역 기록(glob_tok 순서)별 32열, 후보(cand_* 순서)별 8열
    glob_dc: np.ndarray | None = None
    cand_dc: np.ndarray | None = None
    # Rust 전술 계산기(tactical_calc=True일 때만; 아니면 None): 전역 기록(glob_tok 순서)별 24열, 후보(cand_* 순서, 중복 제거 시 대표 행)별 16열(v3 는 19열)
    glob_tc: np.ndarray | None = None
    cand_tc: np.ndarray | None = None

    def to(self, device):
        import torch
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                out[k] = torch.from_numpy(v).to(device, non_blocking=True)
            elif k == "groups":
                out[k] = [(torch.from_numpy(i).to(device, non_blocking=True), kg) for i, kg in v]
                # 전송 전에 항등 순서를 확인해 액터 전방에서 장치 동기화를 피한다.
                if len(v) == 1 and np.array_equal(v[0][0], np.arange(len(self.core_idx))):
                    out["identity_group_idx"] = out[k][0][0]
            else:
                out[k] = v
        return out


@dataclass
class Ragged:
    """一组观测的拼接形式：各段数组首尾相接，用偏移量分界。可直接跨进程传输，组批时全向量化。"""
    header: np.ndarray        # [N, 24] int32（版本 13 及以前的帧解析时补 0）
    tok_ints: np.ndarray      # [ΣT, 5]
    tok_feats: np.ndarray     # [ΣT, 16]
    tok_priv: np.ndarray      # [ΣT, 2]
    tok_off: np.ndarray       # [N+1]
    cand_ints: np.ndarray     # [ΣM, 5]
    cand_feats: np.ndarray    # [ΣM, 4]
    cand_off: np.ndarray      # [N+1]
    mode: np.ndarray | None = None   # [N] 对局模式：0 战斗课程，1 整局（由采集进程填写）
    # Rust 전술 계산기 확장 블록(Obs.tac_glob·tac_cand 를 이은 것; 꺼져 있으면 None). 단계 수준·후보 수준 모두 tok_priv 와 같이 다룬다
    tac_glob: np.ndarray | None = None   # [N, 24]
    tac_cand: np.ndarray | None = None   # [ΣM, 16](v3 는 [ΣM, 19])

    def __post_init__(self):
        # 꺼진 설정(None)에서는 인스턴스 __dict__ 를 예전과 똑같이 둔다(클래스 기본값 None 으로 읽힌다): vars() 로 값을 해시하는 리팩터 게이트·직렬화가 비트 단위로 같다
        for k in ("tac_glob", "tac_cand"):
            if self.__dict__.get(k, 0) is None:
                del self.__dict__[k]

    def __len__(self) -> int:
        return self.header.shape[0]

    @staticmethod
    def from_obs(obs_list: list[Obs], mode: np.ndarray | None = None) -> "Ragged":
        tl = np.array([0] + [o.tok_ints.shape[0] for o in obs_list]); cl = np.array([0] + [o.cand_ints.shape[0] for o in obs_list])
        r = Ragged(np.stack([o.header for o in obs_list]),
                      np.concatenate([o.tok_ints for o in obs_list]), np.concatenate([o.tok_feats for o in obs_list]),
                      np.concatenate([o.tok_priv for o in obs_list]), np.cumsum(tl),
                      np.concatenate([o.cand_ints for o in obs_list]), np.concatenate([_pad_cf(o.cand_feats) for o in obs_list]), np.cumsum(cl))
        r.mode = np.zeros(len(obs_list), np.int64) if mode is None else np.asarray(mode, np.int64)
        have = [o.tac_glob is not None for o in obs_list]
        if any(have):       # 일부 프레임만 블록이 있으면 오류: 빠뜨린 경로를 0으로 가리지 않는다(deck_view 등은 영 블록을 직접 만든다)
            if not all(have) or any(o.tac_cand is None or o.tac_cand.shape[0] != o.cand_ints.shape[0] for o in obs_list):
                raise ValueError("전술 확장 블록(tac_glob·tac_cand)이 일부 프레임에만 있거나 후보 수와 맞지 않는다")
            r.tac_glob = np.stack([o.tac_glob for o in obs_list]).astype(np.float32, copy=False)
            r.tac_cand = np.concatenate([o.tac_cand for o in obs_list]).astype(np.float32, copy=False)
        return r

    def modes(self) -> np.ndarray:
        return self.mode if self.mode is not None else np.zeros(len(self), np.int64)

    @staticmethod
    def concat(parts: list["Ragged"], *, join_columns=None) -> "Ragged":
        def offs(key):
            out, base = [np.zeros(1, np.int64)], 0
            for p in parts:
                o = getattr(p, key)
                out.append(o[1:] + base); base += o[-1]
            return np.concatenate(out)
        columns = {
            "header": [_pad_header(p.header) for p in parts],
            "tok_ints": [p.tok_ints for p in parts],
            "tok_feats": [p.tok_feats for p in parts],
            "tok_priv": [p.tok_priv for p in parts],
            "cand_ints": [p.cand_ints for p in parts],
            "cand_feats": [_pad_cf(p.cand_feats) for p in parts],
            "mode": [p.modes() for p in parts],
        }
        tc = [p.tac_glob is not None for p in parts]
        if any(tc):
            if not all(tc):
                raise ValueError("전술 확장 블록이 있는 Ragged 와 없는 Ragged 를 이을 수 없다")
            columns["tac_glob"] = [p.tac_glob for p in parts]
            columns["tac_cand"] = [p.tac_cand for p in parts]
        arrays = (join_columns(columns) if join_columns else
                  {key: np.concatenate(values) for key, values in columns.items()})
        return Ragged(**arrays, tok_off=offs("tok_off"), cand_off=offs("cand_off"))

    def drop_kind(self, kind: int) -> "Ragged":
        """去掉某一类记录（如类型 17 的整局预生成内容），头部记录数与偏移量随之改。只用于每步排在最后输出的类型（引擎最后才写它们），
        这样其余记录在本步内的下标不变，候选与所属记录的引用照常有效。"""
        keep = self.tok_ints[:, 0] != kind
        if keep.all():
            return self
        step = np.repeat(np.arange(len(self)), np.diff(self.tok_off))
        n = np.bincount(step[keep], minlength=len(self))
        h = self.header.copy(); h[:, 2] = n
        return Ragged(h, self.tok_ints[keep], self.tok_feats[keep], self.tok_priv[keep], np.concatenate([[0], np.cumsum(n)]),
                      self.cand_ints, self.cand_feats, self.cand_off, self.modes(), self.tac_glob, self.tac_cand)

    def select(self, idx: np.ndarray) -> "Ragged":
        """取第 idx 步（任意顺序），返回新的拼接形式。记录与候选的行下标各算一次，三个记录数组、两个候选数组共用（结果与各自重算逐位相同）。"""
        def rows(off):
            lens = off[idx + 1] - off[idx]
            starts = np.repeat(off[idx], lens)
            within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
            return starts + within, np.concatenate([[0], np.cumsum(lens)])
        tr, to = rows(self.tok_off)
        cr, co = rows(self.cand_off)
        return Ragged(self.header[idx], self.tok_ints[tr], self.tok_feats[tr], self.tok_priv[tr], to,
                      self.cand_ints[cr], self.cand_feats[cr], co, self.modes()[idx],
                      None if self.tac_glob is None else self.tac_glob[idx], None if self.tac_cand is None else self.tac_cand[cr])


CORE_BUCKETS = (12, 24, 48)     # 注意力分组的核心数上界；最后一组不设上界
MIN_GROUPED = 256               # 小批（采集进程推理）不分组：多几次小算子调用反而更慢


def _pad_header(h: np.ndarray) -> np.ndarray:
    """旧采集端送来的头部较短（版本 13 及以前 18 列，版本 14 为 24 列）：补 0 到 HEADER_INTS，新加的本幕遭遇历史、Boss 场数按没有算。"""
    return h if h.shape[1] >= HEADER_INTS else np.pad(h, ((0, 0), (0, HEADER_INTS - h.shape[1])))


def _add_boss_refs(r: Ragged) -> Ragged:
    """局外帧末尾补本幕 Boss 记录（第二个 Boss 有就再补一条）：放在本步记录的最后，其余记录在本步内的下标不变，候选与所属记录的引用照常有效。"""
    N = len(r)
    mac = macro_rows(r.header, r.modes())
    ids = r.header[:, 16:18].astype(np.int64) * mac[:, None]
    add = (ids > 0).sum(1)
    if not add.any():
        return r
    n_old = np.diff(r.tok_off); n_new = n_old + add
    off = np.concatenate([[0], np.cumsum(n_new)])
    S = int(off[-1])
    ti = np.zeros((S, r.tok_ints.shape[1]), r.tok_ints.dtype); tf = np.zeros((S, r.tok_feats.shape[1]), r.tok_feats.dtype)
    tp = np.zeros((S, r.tok_priv.shape[1]), r.tok_priv.dtype)
    step_o = np.repeat(np.arange(N), n_old)
    dst = off[step_o] + (np.arange(len(step_o)) - r.tok_off[step_o])
    ti[dst] = r.tok_ints; tf[dst] = r.tok_feats; tp[dst] = r.tok_priv
    for j in (0, 1):
        st = np.flatnonzero(ids[:, j] > 0)
        pos = off[st] + n_old[st] + (ids[st, :j] > 0).sum(1)
        ti[pos, 0] = BOSS_REF; ti[pos, 1] = ids[st, j]; ti[pos, 2] = Zone.NONE; ti[pos, 3] = -1; tf[pos, 0] = j
    h = r.header.copy(); h[:, 2] = n_new
    return Ragged(h, ti, tf, tp, off, r.cand_ints, r.cand_feats, r.cand_off, r.modes(), r.tac_glob, r.tac_cand)


def collate_ragged(r: Ragged, attend: bool | None = None, dedup: str | None = None, *, dense_candidates: bool = True,
                   xmem: bool | None = None, domain_calc: bool | None = None, tactical_calc: bool | None = None,
                   tc_zero: tuple[str, ...] = ()) -> Batch:
    """全向量化的组批（无逐条 Python 循环）。attend：局外帧扩展注意力（决策记录 262），None 时用 ATTEND（建网时按配置设好）。
    dedup：动作去重模式（DEDUP_MODES），None 时用 DEDUP（各进程按配置设好）；"off" 时与原来逐位相同。
    xmem：V4-A 메모리 토큰(mem_*)을 붙일지, None이면 XMEM. False면 mem_* 는 None(기존 배치와 동일).
    domain_calc：Proposal 3 도메인 계산기(glob_dc·cand_dc)를 붙일지, None이면 DOMAIN_CALC. False면 두 필드는 None(기존 배치와 동일).
    tactical_calc：Rust 전술 계산기 확장 블록(glob_tc·cand_tc)을 붙일지, None이면 TACTICAL_CALC. False면 두 필드는 None(기존 배치와 동일).
    tc_zero：tactical_calc 일 때 입력을 0으로 가릴 절제 블록 이름들(tactical_calc.BLOCKS; 평가 전용, 학습은 빈 튜플)."""
    check_run_only(r)
    if r.header.shape[1] < HEADER_INTS:
        r = dataclasses.replace(r, header=_pad_header(r.header))
    attend = ATTEND if attend is None else attend
    dedup = DEDUP if dedup is None else dedup
    xmem = XMEM if xmem is None else xmem
    domain_calc = DOMAIN_CALC if domain_calc is None else domain_calc
    tactical_calc = TACTICAL_CALC if tactical_calc is None else tactical_calc
    # 去重在补 Boss 记录之前按原始记录算（补的记录在每步末尾、不挂在任何记录上，不影响等价类）
    keep = cand_mult = None
    if dedup != "off":
        cls = dedup_classes(r, dedup)
        keep = cls == np.arange(len(cls))
        if keep.all():
            keep = None
        else:
            cand_mult = np.bincount(cls, minlength=len(cls))[keep].astype(np.float32)
    if attend:
        r = _add_boss_refs(r)
    N = len(r)
    n_tok = np.diff(r.tok_off); n_cand = np.diff(r.cand_off)
    S, M = len(r.tok_ints), max(1, int(n_cand.max(initial=0)))
    step_t = np.repeat(np.arange(N), n_tok); loc_t = np.arange(S) - r.tok_off[step_t]
    role = token_role(r.tok_ints[:, 0], r.tok_ints[:, 2])
    is_core = role == -1
    if attend:      # 局外帧：牌组、已有遗物、出怪池、买不起的商品（能力类、特征 17 为 1）、补上的 Boss 记录也进注意力，原来的去处照旧
        k, z = r.tok_ints[:, 0], r.tok_ints[:, 2]
        is_core = is_core | (macro_rows(r.header, r.modes())[step_t] & (((k == TokenKind.CARD) & (z == Zone.DECK)) | ((k == TokenKind.RELIC) & (z == Zone.ALLY))
                                                                        | (k == TokenKind.ENCOUNTER_POOL) | ((k == TokenKind.POWER) & (r.tok_feats[:, 17] > 0))
                                                                        | (k == BOSS_REF)))
        # 被候选直接引用的记录都进注意力（战斗里从弃牌堆、抽牌堆、消耗堆选牌时，候选原来只能用牌自身的嵌入、没有上下文）
        sc = np.repeat(np.arange(N), np.diff(r.cand_off))
        for col in (1, 2):
            a = r.cand_ints[:, col].astype(np.int64); ok = (a >= 0) & (a < np.diff(r.tok_off)[sc])
            is_core[r.tok_off[sc[ok]] + a[ok]] = True
    core_cum = np.cumsum(is_core)
    core_before = np.concatenate([[0], core_cum])[r.tok_off[:-1]]          # 每步之前的核心累计数
    core_rank = core_cum - 1 - core_before[step_t]
    n_core = np.bincount(step_t[is_core], minlength=N) if S else np.zeros(N, np.int64)
    K = max(1, int(n_core.max(initial=0)))
    core_idx = np.zeros((N, K), np.int64); core_mask = np.zeros((N, K), bool)
    core_idx[step_t[is_core], core_rank[is_core]] = np.flatnonzero(is_core); core_mask[step_t[is_core], core_rank[is_core]] = True
    # 能力 → 所属生物（owner 是本步内下标）
    owner = r.tok_ints[:, 3].astype(np.int64)
    pw = np.flatnonzero((role == -2) & (owner >= 0) & (owner < n_tok[step_t]))
    pw_dst = r.tok_off[step_t[pw]] + owner[pw]
    mv = np.flatnonzero((role == -3) & (owner >= 0) & (owner < n_tok[step_t]))
    mv_dst = r.tok_off[step_t[mv]] + owner[mv]
    # 汇总槽
    pool_tok = np.flatnonzero(role >= 0)
    pool_dst = step_t[pool_tok] * N_POOLS + role[pool_tok]
    pool_cnt = np.bincount(pool_dst, minlength=N * N_POOLS).reshape(N, N_POOLS).astype(np.float32)
    # 候选与引用：核心记录引用其上下文表示（位置 = 整批下标），其余引用记录自身嵌入（位置 S + 整批下标）
    glob = np.where(is_core, np.arange(S), S + np.arange(S))
    step_c = np.repeat(np.arange(N), n_cand); loc_c = np.arange(len(step_c)) - r.cand_off[step_c]
    ci_k, cf_k = r.cand_ints, r.cand_feats
    if keep is not None:        # 动作去重：只留代表候选，cand_slot 仍是原来的步内下标（每步的第 0 个候选总是代表，has_cand 不变）
        step_c, loc_c, ci_k, cf_k = step_c[keep], loc_c[keep], ci_k[keep], cf_k[keep]
    dense_width = dense_flat = None
    if dense_candidates:
        dense_width, dense_rank = M, loc_c
        if keep is not None:
            counts = np.bincount(step_c, minlength=N)
            dense_width = max(1, int(counts.max(initial=0)))
            dense_rank = np.arange(len(step_c)) - (np.cumsum(counts) - counts)[step_c]
        dense_flat = step_c * dense_width + dense_rank
    def ref(col):
        a = ci_k[:, col].astype(np.int64)
        g = np.clip(r.tok_off[step_c] + a, 0, max(S - 1, 0))
        return np.where(a >= 0, glob[g] if S else -1, -1)
    # 价值网络的特权汇总：抽牌堆按真实位置加权
    draw = np.flatnonzero(role == 0)
    draw_w = np.exp(-4.0 * r.tok_priv[draw, 0]).astype(np.float32)
    draw_wsum = np.maximum(np.bincount(step_t[draw], weights=draw_w, minlength=N), 1e-6).astype(np.float32)
    glob_tok = np.flatnonzero(r.tok_ints[:, 0] == TokenKind.GLOBAL)
    glob_of = np.full(N, -1, np.int64); glob_of[step_t[glob_tok]] = glob_tok
    enc = np.flatnonzero(role == -4); enc_dst = glob_of[step_t[enc]]; enc = enc[enc_dst >= 0]; enc_dst = enc_dst[enc_dst >= 0]
    roll = np.flatnonzero((r.tok_ints[:, 0] == TokenKind.MOVE) & (r.tok_priv[:, 1] > 0) & (r.tok_priv[:, 0] > 0.5))
    fut = np.flatnonzero(role == -5)
    fut_n = np.bincount(step_t[fut], minlength=N)
    orc = np.flatnonzero(role == -6)
    orc_n = np.bincount(step_t[orc], minlength=N)
    otf = r.tok_feats[orc]      # 原值（未压缩）：0 类别、1 先后、2 子类
    mem = _mem_meta(r, role, step_t, n_tok, N) if xmem else {}
    if domain_calc:     # 补的 Boss 记录不是卡牌、不是全局记录，不影响计算；候选行按去重的 keep 取
        from .domain_calc import compute as _dc_compute
        glob_dc, cand_dc = _dc_compute(r, step_t, glob_tok)
        mem["glob_dc"], mem["cand_dc"] = glob_dc, (cand_dc if keep is None else cand_dc[keep])
    if tactical_calc:   # 블록은 Rust 가 낸 값 그대로: 프레임 행을 전역 기록 순서로 펼치고 후보 행은 중복 제거의 keep 으로 거른다. 없으면 즉시 실패
        if r.tac_glob is None or r.tac_cand is None:
            raise ValueError("tactical_calc 인데 Ragged 에 전술 확장 블록(tac_glob·tac_cand)이 없다: 수집·평가 경로가 블록을 실어 나르지 않았다")
        if r.tac_glob.shape != (N, 24) or r.tac_cand.shape not in ((len(r.cand_ints), 16), (len(r.cand_ints), 19)):    # 19: 스키마 v3
            raise ValueError(f"전술 확장 블록 모양 불일치: tac_glob {r.tac_glob.shape}, tac_cand {r.tac_cand.shape}")
        tg, tcn = r.tac_glob[step_t[glob_tok]], r.tac_cand if keep is None else r.tac_cand[keep]
        if tc_zero:
            from .tactical_calc import zero_blocks
            tg, tcn = zero_blocks(tg, tcn, ci_k[:, 0], tc_zero)
        mem["glob_tc"], mem["cand_tc"] = np.ascontiguousarray(tg, np.float32), np.ascontiguousarray(tcn, np.float32)
    # squash 的结果是新数组：已是 float32 时不再多拷一遍（copy=False；别的类型照常转换）
    return Batch(r.tok_ints.astype(np.int64), squash(r.tok_feats).astype(np.float32, copy=False), pw, pw_dst, mv, mv_dst, pool_tok, pool_dst, pool_cnt,
                 core_idx, core_mask, ci_k.astype(np.int64), squash(cf_k).astype(np.float32, copy=False), step_c, loc_c,
                 ref(1), ref(2), n_cand > 0, draw, step_t[draw], draw_w, draw_wsum,
                 r.header[:, 1].astype(np.int64), r.modes().astype(np.int64), macro_rows(r.header, r.modes()),
                 glob_tok, r.header[step_t[glob_tok], 16:18].astype(np.int64), M, _groups(n_core, K),
                 glob_hist=squash(r.header[step_t[glob_tok], 18:21].astype(np.float32)),
                 glob_last=r.header[step_t[glob_tok], 21:23].astype(np.int64),
                 glob_stage=r.header[step_t[glob_tok], 24:26].astype(np.float32),
                 glob_draw=_draw_feats(r, step_t, glob_tok),
                 glob_shop=_shop_feats(r, step_t, glob_tok),
                 glob_v18=_v18_feats(r, step_t, glob_tok),
                 glob_v19=_v19_feats(r, step_t, glob_tok),
                 gain_tok=(gt := np.flatnonzero((r.tok_ints[:, 0] == TokenKind.OPTION) & (r.tok_feats[:, 15] > 0))),
                 gain_id=np.rint(r.tok_feats[gt, 15]).astype(np.int64),
                 enc_src=enc, enc_dst=enc_dst,
                 priv_enc=np.rint(r.tok_priv[glob_tok, :2]).astype(np.int64), priv_enc_step=step_t[glob_tok],
                 roll_tok=roll, roll_step=step_t[roll],
                 fut_tok=fut, fut_step=step_t[fut], fut_code=fut_code(r.tok_feats[fut]),
                 fut_w=(1.0 / np.maximum(fut_n[step_t[fut]], 1)).astype(np.float32),
                 orc_tok=orc, orc_step=step_t[orc],
                 orc_slot=(np.clip(np.rint(otf[:, 0]), 0, 11) * 4 + np.clip(np.rint(otf[:, 1]), 0, 3)).astype(np.int64),
                 orc_sub=np.clip(np.rint(otf[:, 2]), 0, 31).astype(np.int64),
                 orc_w=(1.0 / np.maximum(orc_n[step_t[orc]], 1)).astype(np.float32), attend=bool(attend), dedup=dedup,
                 cand_mult=cand_mult, ca_dense_W=dense_width, ca_dense_flat=dense_flat, **mem)


def _mem_meta(r: Ragged, role: np.ndarray, step_t: np.ndarray, n_tok: np.ndarray, N: int) -> dict:
    """V4-A 메모리 토큰(Batch.mem_*)을 numpy로 만든다. 메모리 = 汇总槽(0–4)·能力与战斗计数(−2)·招式预告(−3) 역할의 모든 기록.
    출신 경로(汇总槽 평균, 소유 생물에 가산)는 그대로 두고 이 기록들을 따로 한 번 더 노출할 뿐이다. 특징은 원값(squash 전)을 읽는다."""
    kind = r.tok_ints[:, 0].astype(np.int64)
    mt = np.flatnonzero((role >= 0) | (role == -2) | (role == -3))
    k = kind[mt]
    mrole = np.where(role[mt] >= 0, role[mt], np.where(k == TokenKind.COMBAT_STAT, 6, np.where(k == TokenKind.MOVE, 7, 5))).astype(np.int64)
    # 소유자: 本步内下标 → 배치 번호; 생물이면 플레이어 / 적 站位(aux, 0–7), 카드면 10, 그 밖(전역 등) 11, 없으면 0
    st = step_t[mt]
    own = r.tok_ints[mt, 3].astype(np.int64)
    ok = (own >= 0) & (own < n_tok[st])
    og = np.where(ok, r.tok_off[st] + np.where(ok, own, 0), 0)
    ok_kind = np.where(ok, kind[og] if len(og) else og, -1)
    is_player = r.tok_feats[og, 5] > 0.5 if len(og) else np.zeros(0, bool)
    slot = np.clip(r.tok_ints[og, 4].astype(np.int64), 0, 7) if len(og) else og
    owner = np.where(~ok, 0, np.where(ok_kind == TokenKind.CREATURE, np.where(is_player, 1, 2 + slot),
                                       np.where((ok_kind == TokenKind.CARD) | (ok_kind == TokenKind.SELECTED_CARD), 10, 11))).astype(np.int64)
    f0 = np.rint(r.tok_feats[mt, 0]).astype(np.int64) if len(mt) else np.zeros(0, np.int64)
    sub = np.where(k == TokenKind.MOVE, np.clip(f0, 0, 3), np.where(k == TokenKind.COMBAT_STAT, 4 + np.clip(f0, 0, 4), 9)).astype(np.int64)
    cnt = np.bincount(st, minlength=N) if len(mt) else np.zeros(N, np.int64)
    W = max(1, int(cnt.max(initial=0)))
    rank = np.arange(len(mt), dtype=np.int64) - (np.cumsum(cnt) - cnt)[st]       # mt는 오름차순 → 단계 번호도 오름차순
    moff = np.zeros(N + 1, np.int64)
    moff[1:] = np.cumsum(cnt + 1)                                                # 단계마다 null 키 1개 포함
    mdest = (moff[st] + 1 + rank).astype(np.int64)                               # 패킹 K·V 버퍼에서의 위치
    return {"mem_tok": mt.astype(np.int64), "mem_role": mrole, "mem_owner": owner, "mem_sub": sub,
            "mem_flat": (st * W + rank).astype(np.int64), "mem_W": W,
            "mem_off": moff, "mem_dest": mdest}


def _draw_feats(r: Ragged, step_t: np.ndarray, glob_tok: np.ndarray) -> np.ndarray:
    """版本 16 的有效抽牌（决策记录 204）：[出牌途中能否抽牌, 手牌空位 / 10]，战斗外为 [1, 0]。
    版本 15 及以前的帧（实机桥接换新引擎之前、队列里的旧轨迹）没有这两项，按能抽牌、空位 = 10 − 手牌张数算，不当成禁止抽牌。"""
    h = r.header[step_t[glob_tok]]
    old = h[:, 0] < 16
    hand = (r.tok_ints[:, 0] == TokenKind.CARD) & (r.tok_ints[:, 2] == Zone.HAND)
    n_hand = np.bincount(step_t[hand], minlength=len(r))[step_t[glob_tok]]
    can = np.where(old, 1, h[:, 26]).astype(np.float32)
    space = np.where(old, np.maximum(0, 10 - n_hand), h[:, 27]) * (h[:, 11] > 0)
    return np.stack([can, space.astype(np.float32) / 10.0], 1)


def _shop_feats(r: Ragged, step_t: np.ndarray, glob_tok: np.ndarray) -> np.ndarray:
    """版本 17 的商店删牌（第十五份外部评审，决策记录 209）：[已删次数 / 5, 下一次删牌价格 / 300]；版本 16 及以前的帧没有，为 0（走清零的映射）。"""
    h = r.header[step_t[glob_tok]]
    new = (h[:, 0] >= 17)[:, None]
    return np.where(new, h[:, 28:30].astype(np.float32) / np.array([5.0, 300.0], np.float32), 0.0).astype(np.float32)


def _v18_feats(r: Ragged, step_t: np.ndarray, glob_tok: np.ndarray) -> np.ndarray:
    """版本 18（决策记录 210）：[还没领的卡牌奖励个数 / 3, 下回合名义抽牌张数 / 10]；版本 17 及以前的帧没有，为 0（走清零的映射）。"""
    h = r.header[step_t[glob_tok]]
    new = (h[:, 0] >= 18)[:, None]
    return np.where(new, h[:, 30:32].astype(np.float32) / np.array([3.0, 10.0], np.float32), 0.0).astype(np.float32)


def _v19_feats(r: Ragged, step_t: np.ndarray, glob_tok: np.ndarray) -> np.ndarray:
    """版本 19（决策记录 227）：[留到下回合的手牌张数 / 10, 下回合实际能进手的张数 / 10]；版本 18 及以前的帧没有，为 0（走清零的映射）。"""
    h = r.header[step_t[glob_tok]]
    new = (h[:, 0] >= 19)[:, None]
    return np.where(new, h[:, 32:34].astype(np.float32) / 10.0, 0.0).astype(np.float32)


def macro_rows(header: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """整局里战斗之外的决策：不在战斗中，且不是战斗、结束、卡住这几类（与 actor.is_macro 一致）。"""
    return (modes == 1) & (header[:, 11] == 0) & ~np.isin(header[:, 1], [DecisionKind.COMBAT, DecisionKind.GAME_OVER, DecisionKind.STUCK])


# 정합 검사(평가·브리지 리팩토링 W1-7): 전투 과제(모드 0)에는 오지 않는, 런에서만 나오는 결정(지도·상점·휴식·보물)
RUN_ONLY_DECISIONS = np.array([DecisionKind.MAP, DecisionKind.SHOP, DecisionKind.REST_SITE, DecisionKind.TREASURE], np.int64)


def check_run_only(r: Ragged) -> None:
    """모드 0(전투) 행에 런 전용 결정이 있으면 예외: Ragged.from_obs에서 모드를 빠뜨렸거나 손으로 조립한 런 배치다
    (12/07 사고 S1; 빠뜨리면 전투 밖 결정이 전투용 정책·가치 헤드로 가 조용히 틀린다). 검사만 하고 조립 결과는 바꾸지 않는다."""
    bad = (r.modes() == 0) & np.isin(r.header[:, 1], RUN_ONLY_DECISIONS)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"모드 0(전투) 행 {int(bad.sum())}개에 런 전용 결정이 있다(첫 행 {i}, 결정 {int(r.header[i, 1])}): "
                         "런 프레임은 Ragged.from_obs(obs, mode=[MODE_RUN, ...])으로 모드를 넘긴다")


def _groups(n_core: np.ndarray, K: int) -> list:
    if len(n_core) < MIN_GROUPED:
        return [(np.arange(len(n_core)), K)]
    bucket = np.searchsorted(np.array(CORE_BUCKETS), n_core)
    out = []
    for g in np.unique(bucket):
        idx = np.flatnonzero(bucket == g)
        out.append((idx, max(1, int(n_core[idx].max()))))
    return out


def collate(obs_list: list[Obs]) -> Batch:
    return collate_ragged(Ragged.from_obs(obs_list))
