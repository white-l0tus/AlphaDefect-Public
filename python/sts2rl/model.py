"""候选打分的策略/价值网络。

记录嵌入 = 词表 ID 嵌入 + 附加 ID 嵌入 + 类型、区域嵌入 + 数值特征的线性映射。
能力的嵌入加到所属生物上；怪物的招式预告（当前这一招及之后几招）经一个小 MLP 加到所属怪物上，最后一层清零初始化；汇总槽（抽牌堆、弃牌堆、消耗堆、牌组、已有遗物）取平均，作为 5 个额外记录参与注意力。
候选得分 = MLP([A 的表示, B 的表示, 动作类型嵌入, 候选词表嵌入, 候选数值, 全局表示])。
价值网络另外读取“抽牌堆顶部”的特权汇总（按真实顺序加权），策略网络看不到。
牌组打分头（deck_score）读同一个编码器在“局面视图”（features.deck_view）上的全局表示，预测这副牌打本幕 Boss 的成绩。
整局里的局外决策（选路线、抓牌、事件、商店、休息处，见 features 的 macro）用单独的候选打分头和价值头，与战斗共用编码器：
两类决策的回报尺度、时间跨度都不同，共用一个头时互相干扰。旧检查点没有这两个头，加载时从战斗的头复制，输出不变。
宽度、层数可配置，以便在租用机上做扩容对比；新增输入按“补零”扩展，保持旧检查点的输出不变。
"""
from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import domain_calc as _dc
from . import tactical_calc as _tc
from . import features as _features
from .content import CHARACTERS, character_lut, content_table, legacy_content_names, remap_columns
from sts2env.protocol import TokenKind, Zone

from .features import N_POOLS
# 가중치 사전 적재 규칙(새 헤드 표, 어휘 행, load_state)은 model_state.py 에 있고 여기서 다시 내보낸다(설계서 4.3절 등급 A).
# UNK_ID 는 동결 구역의 _vemb 가 이 모듈의 전역으로 읽는다(값은 F0-a 상수 지문으로 고정).
from .model_state import (  # noqa: F401
    _NEW_HEADS, _REMAP_SEEN, _VOCAB_TABLES, UNK_ID, WAS_UNK_PREFIXES, checkpoint_content_names, load_state, was_unk_ids, zero_new_vocab,
)

# ================================================================================================ 동결 구역 안내
# 설계서 4.3절 등급 C(동결): 컴파일 역전파 사고(원인 미상, forward_all 분할판의 비유한 기울기) 때문에 파일·이름·본문을 바꾸지 않는다.
# 주석만 추가할 수 있다. 구역: ModelConfig 와 아키텍처 상수, _mha, CandAttnBlock, XRead, PolicyValueNet 전체(__init__ 의 등록 순서 포함),
# 토큰 종류 상수, _split_v*, _split, _zero_sum, _install_ca_eager. 지문 대조: tests/test_frozen_zone.py, refactor_gate F0-a
# (함수 55개 · 읽는 상수 36개 · __module__ == "sts2rl.model"). 아키텍처 변경은 8.3절의 규약대로 그 자리에 넣고 기준선을 다시 찍는다.


# ---------------------------------------------------------------- 동결 구역 부속 시작: ModelConfig(필드 이름·순서·기본값은 F0-c)
@dataclass
class ModelConfig:
    vocab_size: int = 4096          # 预留余量，新内容追加 ID 时不必改网络形状
    d: int = 128
    layers: int = 2
    heads: int = 4
    ff_mult: int = 2
    n_kinds: int = 16
    n_zones: int = 16
    n_actions: int = 32
    n_decisions: int = 16
    n_modes: int = 4                # 对局模式：0 战斗课程，1 整局
    # 内容先验追加附魔效果表的各列（content.enchant_effects，决策记录 180）；False 为原来的表。打开后旧检查点照常载入（新列补 0）
    content_enchant: bool = False
    # 内容先验再追加卡牌升级后变化的各列（决策记录 264：费用、关键字、数值变量的变化）；排在最后、清零映射，打开时输出不变
    content_upgrade: bool = False
    # 观测格式版本 16 的新信息（决策记录 204、205）：有效抽牌、事件选项里展示过的牌型与换回的遗物、休息前确定的回血、会员卡折后价，
    # 各走清零的映射；False 时不建这些层，网络与原来完全相同
    obs_v16: bool = False
    # 观测格式版本 17 的新信息（决策记录 209）：商店删牌次数与下一次价格、能力在列表里的先后、无休手斧与流星锤的回手资格，
    # 走清零的映射与门控；False 时不建这些层
    obs_v17: bool = False
    # 观测格式版本 18 的新信息（决策记录 210）：还没领的卡牌奖励个数、下回合抽牌张数、问号房实际概率、滑脚木桥重抽候选池，
    # 走清零的映射与门控；奖励分组的区域 13–15 的嵌入行在上线时清零（train.py）。亮出来的奖励牌是新的记录，奖励页与选牌这两类决策上线时不保证输出不变
    obs_v18: bool = False
    # 观测格式版本 19 的新信息（决策记录 227）：候选级的当场格挡、冰霜被动变化、做完这一步结束回合的预计掉血与剩余生命（cand_v19），
    # 留到下回合的手牌张数与下回合实际进手张数（v19_lin），商店里买不起的商品（能力类记录挂在全局记录上，乘 shop_gate），
    # 事件选项上整个事件的 DynamicVars（选项记录 8–11、16–19，feat_v19）。
    # 全部清零初始化，上线时输出不变；没打开时买不起的商品记录一律不计入（旧模型读版本 19 的帧与读版本 18 的帧输出相同）
    obs_v19: bool = False
    # 观测格式版本 26（Fool 第三版，观测独立核查.md 第十二节）：候选特征 12、13（这一步当场得到的能量、之后进手的牌数），走清零初始化的 cand_v26，上线时输出不变
    obs_v26: bool = False
    # 观测格式版本 27（Fool 第四版，观测格式.md 四之十二）：手牌记录 20、21（游戏给牌算的标黄、标红），走清零初始化的 feat_v27，上线时输出不变。
    # 没打开时这两列不进任何映射（旧模型读版本 27 的帧与读版本 26 的帧输出相同）
    obs_v27: bool = False
    # 整局预生成内容（决策记录 259）：价值头另看游戏开局就抽好的后续遭遇、Boss、事件、先古之民（记录类型 17，特权，只在训练采集时有），
    # 作为与动作无关的外生输入降低局外优势的噪声；策略看不到。打开时采集进程的 reset 带 future_content，新层清零初始化，上线时价值输出不变
    future_content: bool = False
    # 分类价值头（HL-Gauss，Farebrother 等 2024；决策记录 261）：价值头另接一个分桶输出，回报在 [hl_min, hl_max] 上分 hl_bins 个桶，
    # 按高斯平滑的软标签用交叉熵训练，价值取各桶中心的期望。上线时用的价值仍是原来的数值头，hl_beta（缓冲，学习端按版本设）
    # 从 0 升到 1 时逐步换成分类头的期望；hl_beta 为 0 时价值输出与没有它时逐位相同
    value_hl: bool = False
    hl_bins: int = 128
    hl_min: float = -2.5
    hl_max: float = 8.0
    # 分类头只读主干（决策记录 261 补记二）：分类头的输入先 detach，交叉熵只训练分类头自己、不回传编码器；主干仍由数值价值头的均方误差训练
    # （train.py 里数值头的权重不随 hl_beta 降）。第一次上线没有这一项，交叉熵练起来后占了主干梯度的 46%，数值头被挤到三分之一
    hl_detach: bool = False
    # 战斗短程辅助头（决策记录 261）：从价值头的输入另接一个小网络，预测本场战斗输赢（对数几率）与从这一步到本场结束还要掉的血（占最大生命），
    # 只作辅助损失训练共享表示，不进优势、不改策略与价值的输出
    combat_aux: bool = False
    # 局外帧扩展注意力（决策记录 262）：局外决策帧里牌组、已有遗物、本幕出怪池、商店里买不起的商品与补上的本幕 Boss 记录也作为核心记录进注意力
    # （features.collate_ragged 的 attend）。类型 16（出怪池）、18（Boss 记录）超出 kind_emb 的 16 行，另用一张小表 kind_x。
    # 注意力里多了记录，原有记录的注意力权重被稀释，打开时输出必然改变（不能像清零初始化那样保持不变）
    macro_attend: bool = False
    # 预知记录（决策记录 280，只进价值头）：近期卡牌奖励、药水、精英遗物、遗物袋、问号房的推算结果（引擎类型 20）。
    # 打开时采集进程的 reset 带 oracle；新层的输出映射清零初始化，上线时价值输出不变
    oracle: bool = False
    # 候选条件化的未来读数头（2026-11-16，愚者决策记录第 25 条；reports/2026-11-15_未来推演上下文与低算力规划 第 6 节首选方案的不推演版本）：
    # 战斗候选头的输入 z = [候选引用 A、B，动作嵌入，全局 g] 另接一个小网络 fh_pred，预测“走这个候选之后 fh_h 步”的读数
    # （fh_dims 维：价值变化、血量变化、敌人剩余生命比例变化、这几步内打赢、这几步内输掉；标签见 actor.future_labels，只用真实所选的那一步）；
    # 读数（detach）再经小网络 fh_res 成为候选打分的残差，fh_res 最后一层清零初始化，上线时策略输出不变。只作用于战斗候选（局外候选的头不动）
    future_head: bool = False
    fh_dims: int = 5
    # 回灌一次（AlphaFold 式 recycling；2026-11-20，铁甲战士决策记录第 26 条，用户：“直接做完整回灌”）：第一遍不反传梯度，
    # 用它的候选对数几率、概率与这一步的分布统计（熵、最大概率、前两名之差、候选数），经清零初始化的线性层加到
    # 被候选引用的记录（cand_a、cand_b）与各汇总槽上，整个编码器再前向一遍；候选的动作嵌入另加一份。策略、价值等输出都取第二遍的。
    # 价值不回灌：价值头吃特权特征（抽牌顺序、预抽遭遇等），回灌进策略等于让策略读到未来随机数（决策记录 161、214）。
    # 打开后旧检查点照常载入（rcy_ 各层为 0，model._NEW_HEADS），上线时输出与不回灌逐位相同
    recycle: bool = False
    # 观测格式 29（2026-11-20，铁甲战士决策记录第 27 条；研究报告/2026-11-20_全角色观测缺口调研/R3-格式29规格.md）：记录特征 22–29
    # （按记录类型分块，各类型各自编号）经 feat_v29、候选特征 14–19（战斗内、战斗外两块）经 cand_v29 进模型，两层都清零初始化，
    # 打开后旧检查点照常载入、上线时输出不变。格式 28 及以前的帧这几列补 0
    obs_v29: bool = False
    fh_detach: bool = False     # 为真时读数头读 z 的 detach 副本（辅助损失不传回主干）
    # 候选之间的注意力头（2026-12-03，Candidate-to-Candidate Transformer Head）：同一步的候选先经 ca_in 投到 d 维，
    # 过 cand_attn_layers 个 Pre-LN 块（候选之间的自注意力 → 候选到核心记录上下文的交叉注意力（cand_attn_cross）→ 前馈），
    # 归一化后经清零初始化的 ca_out / ca_out_m（战斗 / 局外）加到候选打分上。打开时旧检查点照常载入（ca_ 各层不在检查点里，model._NEW_HEADS），
    # 上线时策略输出与没有它时逐位相同；学习端单独成一组（train.py 的 "ca"），不交给 Muon（muon.select 按名字排除 ca_）
    cand_attn: bool = False
    cand_attn_layers: int = 2
    cand_attn_heads: int = 4
    cand_attn_cross: bool = True
    # 架构 1（2026-12-03，Unified Entity-Action Joint Transformer）：候选也作为记录进主干编码器（核心记录 + N_POOLS 个汇总槽 + 候选），
    # 从第 1 层起与核心记录互相注意；全局表示 g 对三者一起取平均，价值头直接看到合法候选与候选特征。候选记录 = uc_in([A 的嵌入, B 的嵌入, 动作嵌入])
    # + uc_type_emb（+ ln(cand_mult) × uc_mult_emb，动作去重时）。候选打分改读 act + 候选在编码器里的上下文表示（c_ctx）。
    # 注意力里多了记录，打开时输出必然改变（不能清零初始化保持不变）；旧检查点照常载入（uc_ 各层不在检查点里，model._NEW_HEADS）
    unified_cand: bool = False
    # 架构 2（2026-12-03）：候选注意力头（cand_attn）的自注意力对数几率另加成对的关系偏置 E_ij（同一 A、同一 B、同一动作、同一 ID、费用 / 伤害 / 格挡之和，
    # 经小网络 ca_edge_mlp 变成每头一个数）；最后一层清零初始化，上线时输出逐位不变。只在 cand_attn 打开时生效
    cand_edge_bias: bool = False
    # 架构 2：每一步的有效候选打分减去本步平均（零和），再铺进 logits；log_softmax 不变，只去掉每步一个共同的平移自由度
    cand_zero_sum: bool = False
    public_value_head: bool = False
    pub_val_stop_grad: bool = True
    public_value_hl: bool = False
    # ---- v4 (run10_v4a, 2026-12-06; experiments/fool114/fable_arch_training_leap_research_20261206.md 3.2–3.6). 전부 기본 False:
    # 모두 끄면 건너뛰는 분기만 남아 run9_v3와 출력이 비트 단위로 같다(tests/test_v4_a1_arch.py). 각 플래그는 독립적으로 켜고 끌 수 있어 요소별 분해가 가능하다.
    # V4-A 교차 주의 메모리(XMem): 주의 밖 토큰(뽑을·버린·소멸 더미, 덱, 유물, 파워·전투 계수, 행동 예고)을 단계별 메모리로 두고,
    # 활성 토큰(core + 5슬롯 + 후보)이 트렁크 xmem_layers 층(0부터 센 번호) 뒤에서 교차 주의로 읽는다. K·V 투영은 읽기 블록들이 공유한다.
    # 단계마다 학습되는 null 키 1개를 두어 메모리가 빈 행도 전부 −inf인 소프트맥스가 생기지 않는다. 기존 5슬롯 평균·가산 경로는 그대로 남는다
    xmem_attn: bool = False
    xmem_layers: tuple = (1, 3, 5, 7)
    xmem_gate_init: float = 0.1
    # V4-B 유형별 수치 스템(TNS): (토큰 종류 16 + 전투 계수 하위 유형 5)별 블록 선형 → SiLU → 선형을 기존 임베딩에 더하고,
    # 핵심 토큰(플레이어·적·카드·전역·전투 계수)과 후보(전투·비전투)의 핵심 수치 열에 조각 선형 인코딩(PLE)을 붙인다
    typed_stem: bool = False
    stem_hidden: int = 128
    # V4-B 공유 ID 표(경량화 보고서 B-2): 어휘 ID 표 10개(id, aux, cand, boss, boss2, hist_n, hist_e, enc_next, enc_bag, enc_seen)를
    # shared_id_rows × d 표 하나 + 역할별 학습 gain 벡터(ID_ROLES)로 묶는다. shared_id_rows 이상인 ID는 <unk>(1)로 접는다
    shared_id_emb: bool = False
    shared_id_rows: int = 2816
    # V4-E 생존 곡선 보조 헤드: 전역 표현 g에서 마일스톤 4개(1막 보스, 2막 보스, 3막 보스1, 최종 클리어) 도달 확률(BCE)과
    # 사망 층 분포(SURV_BINS 범주, 마지막 범주는 클리어; CE)를 예측한다. 보상에는 들어가지 않는 표현 학습용 보조 손실(TrainConfig.survival_coef)
    survival_head: bool = False
    # Proposal 3 도메인 계산기(2026-12-09, sts2rl/domain_calc.py): 조립에서 공개 정보로 계산한 glob_dc [G, 32](다음 손패 2단계 초기하 예측,
    # 보스 페이스, 덱 곡선)와 cand_dc [C, 8](덱 안 같은 카드 사본 수 등)을 0 초기화한 편향 없는 사영(self.dc)으로 전역 기록 임베딩·후보 행동
    # 임베딩에 더한다. 켜고 막 올린 순간 출력이 꺼진 것과 같다. 학습 쪽은 pub_hl 뒤 맨 끝 그룹 "dc", Muon 제외(optim_setup)
    domain_calc: bool = False
    # Rust 결정적 전술 계산기(2026-12-10 설계서 트랙 B, sts2rl/tactical_calc.py): Rust 어댑터가 프레임 옆에 붙이는 확장 블록 glob_tc [G, 24]·cand_tc [C, 16]을
    # 0 초기화한 편향 없는 사영(self.tc: 선형 23열 + 권능 임베딩 13행 + 후보 선형 16열)으로 전역 기록 임베딩·후보 행동 임베딩에 더한다. 0 꺼짐, 1 스키마 v1, 2 공포 공통 임베딩(v2),
    # 3 턴 탐색 3열(v3: cand_tc [C, 19], 후보 선형 19열).
    # 켜고 막 올린 순간 출력이 꺼진 것과 같다. 학습 쪽은 dc 뒤 맨 끝 그룹 "tc", Muon 제외(optim_setup)
    tactical_calc: int = 0
    survival_mode: str = "softmax"
    survival_split_ooc: bool = False  # True면 비전투(macro) 생존 예측을 전용 surv_head_m으로 분기한다.
    combat_aux_v5: bool = False
    cand_room_head: bool = False
    cand_room_detach: bool = True
    combat_aux_v5_detach: bool = True
    char_adapter: int = 0  # 캐릭터별 병렬 어댑터 폭, 0이면 끔
    # 전투 종료 HP 분포 헤드: 공개 전역 표현 g에서 이번 전투가 끝날 때의 HP를 1 HP 단위 범주로 예측한다.
    # 0번 칸은 사망 전용이고 1번부터가 생존 HP다(마지막 칸은 그 이상 전부). detach=True면 트렁크를 건드리지 않는 탐침이 된다.
    combat_hp_dist: bool = False
    combat_hp_dist_detach: bool = False
    hp_dist_bins: int = 256
# ---------------------------------------------------------------- 동결 구역 부속 끝: ModelConfig


# ---------------------------------------------------------------- 동결 구역 부속 시작: 아키텍처 상수(F0-a 상수 지문)
# 预知记录的编码数：类别（0–11）× 本类里的先后（0–3）；子类（稀有度、是否升级、房间类型等，0–31）另一张表。见 features.collate_ragged
ORC_SLOTS, ORC_SUBS = 12 * 4, 32

# 整局预生成内容记录的位置编码数：第几幕之后（3）× 类别（5）× 本类里的先后（8）× 是否弱池位（2），见 features.fut_code
FUT_CODES = 3 * 5 * 8 * 2
RCY_C, RCY_S = 6, 4      # 回灌特征：每个候选 6 维、每一步 4 维（PolicyValueNet._recycle）
V29_TF, V29_KINDS, V29_CF = 8, 16, 6     # 格式 29：记录新列 8 项（按记录类型 0–15 分块）、候选新列 6 项（战斗内外两块）

# ---- v4 상수 (ModelConfig.xmem_attn / typed_stem / shared_id_emb / survival_head)
# 공유 ID 표의 역할 순서(sid_gain 행). 각 역할은 기존 표 이름과 1:1로 대응한다
ID_ROLES = ("id_emb", "aux_emb", "cand_id_emb", "boss_emb", "boss2_emb", "hist_n_emb", "hist_e_emb", "enc_next", "enc_bag", "enc_seen")
XM_ROLES, XM_OWNERS, XM_SUBS = 8, 12, 10    # features.MEM_* 와 같은 값(메모리 역할 / 소유자 / 하위 코드의 개수)
STEM_F = 30                                  # 스템이 읽는 토큰 특징 열 수(TOK_FEATS; 옛 형식은 0으로 채움)
STEM_TYPES = 21                              # 토큰 종류 0–15 + 전투 계수 하위 유형 0–4
# 조각 선형 인코딩: 원값 구간 경계 18개(17구간). 입력 특징은 squash(부호 log1p)된 값이라 경계도 같은 변환을 거친다
PLE_EDGES = (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 45, 70, 110, 200, 400)
# 핵심 수치 열(토큰): 0 플레이어 생물, 1 적 생물, 2 카드(손패 등 모든 카드·선택된 카드), 3 전역, 4 전투 계수
PLE_TOK_COLS = ((0, 1, 2, 16, 17, 18, 19, 3), (0, 1, 2, 6, 7, 8, 16, 17), (0, 5, 6, 16, 17, 7, 8, 3), (4, 5, 6, 7, 9, 3, 1, 12), (1, 2, 3, 4, 5, 6, 7, 8))
# 핵심 수치 열(후보): 0 전투 후보(목표 피해, 타수, 총피해, 즉시 방어, 냉기 변화, 턴 종료 예상 피해, 남는 HP, 얻는 에너지), 1 비전투 후보(가격 등)
PLE_CAND_COLS = ((4, 5, 6, 8, 9, 10, 11, 12), (0, 1, 2, 3, 4, 5, 6, 7))
SURV_MILESTONES = 4                          # 1막 보스, 2막 보스, 3막 보스1, 최종 클리어
SURV_BINS = 56                               # 사망 층 0–54 + 클리어(55)
HP_DIST_BINS = 256                           # 전투 종료 HP: 사망(0) + 생존 HP 1–254 + 255 이상(255). hp_dist_bins의 기본값과 같다
# ---------------------------------------------------------------- 동결 구역 부속 끝: 아키텍처 상수


def packed_meta(core_idx: np.ndarray, core_mask: np.ndarray) -> dict:
    """打包注意力（PolicyValueNet._attend_packed）要的偏移与下标，在组批线程里用 numpy 算好，随整批一起拷到显卡
    （2026-10-28，决策记录 158）：前向里不再需要 nonzero、取总长、求最长序列这些会让主机等显卡的操作。"""
    B = core_mask.shape[0]
    n = core_mask.sum(1).astype(np.int64)
    L = n + N_POOLS
    offsets = np.zeros(B + 1, np.int64); offsets[1:] = np.cumsum(L)
    rows, cols = np.nonzero(core_mask)
    return {"pk_offsets": offsets, "pk_len": L, "pk_core_tok": core_idx[rows, cols].astype(np.int64),
            "pk_dest_core": (offsets[rows] + cols).astype(np.int64),
            "pk_dest_pool": ((offsets[:-1] + n)[:, None] + np.arange(N_POOLS)).reshape(-1),
            "pk_seg": np.repeat(np.arange(B, dtype=np.int64), L), "pk_T": int(offsets[-1]), "pk_max": int(L.max(initial=N_POOLS))}


def unified_packed_meta(core_idx: np.ndarray, core_mask: np.ndarray, cand_step: np.ndarray) -> dict:
    """架构 1（ModelConfig.unified_cand）的打包注意力下标，与 packed_meta 同样在组批线程里用 numpy 算好（packed_meta 的 pk_* 不变，另给 upk_*）。
    样本 i 的序列 = 核心记录（按 core_idx 顺序）+ N_POOLS 个汇总槽 + 本步的候选（按本步内的先后），长 L_i = n_core + N_POOLS + n_cand。
    upk_dest_cand[c] 为整批第 c 个候选行在打包序列里的位置（没有候选时为空的 int64 数组）。"""
    B = core_mask.shape[0]
    n = core_mask.sum(1).astype(np.int64)
    cs = np.asarray(cand_step, np.int64).reshape(-1)
    C = int(cs.shape[0])
    m = np.bincount(cs, minlength=B).astype(np.int64) if C else np.zeros(B, np.int64)
    L = n + N_POOLS + m
    offsets = np.zeros(B + 1, np.int64); offsets[1:] = np.cumsum(L)
    rows, cols = np.nonzero(core_mask)
    if C:
        coff = np.zeros(B + 1, np.int64); coff[1:] = np.cumsum(m)
        if bool((cs[1:] >= cs[:-1]).all()):        # collate_ragged 组出的批：步号不减，稠密序号就是本步内的先后
            rank = np.arange(C, dtype=np.int64) - coff[cs]
        else:       # 一般情形：按步稳定排序后的先后（候选之间没有位置编码，步内顺序不影响结果）
            order = np.argsort(cs, kind="stable")
            rank = np.empty(C, np.int64); rank[order] = np.arange(C, dtype=np.int64) - coff[cs[order]]
        dest_cand = offsets[cs] + n[cs] + N_POOLS + rank
    else:
        dest_cand = np.zeros(0, np.int64)
    return {"upk_offsets": offsets, "upk_len": L, "upk_core_tok": core_idx[rows, cols].astype(np.int64),
            "upk_dest_core": (offsets[rows] + cols).astype(np.int64),
            "upk_dest_pool": ((offsets[:-1] + n)[:, None] + np.arange(N_POOLS)).reshape(-1).astype(np.int64),
            "upk_dest_cand": dest_cand.astype(np.int64),
            "upk_seg": np.repeat(np.arange(B, dtype=np.int64), L), "upk_T": int(offsets[-1]), "upk_max": int(L.max(initial=N_POOLS))}


# 候选注意力的分桶（cand_attn_meta）：固定宽度的桶 (候选数上限 W, 核心记录数上限 K)，按顺序取第一个装得下的；都装不下的步进尾桶。
# 按 run7b 实测的 (n_cand, n_core) 分布标定（batch_dump.pkl 65,536 步，action_dedup=all；2026-12-03）：
#   (8, 16) ≈ 79.5% 的步，(16, 24) ≈ 16.3%，(8, 80)（地图步：候选 1–2 个、核心记录 ≈ 65）≈ 3.4%，尾桶 ≈ 0.8%。
# 相对旧的 (16, 24)、(32, 32)、尾桶（按 16 取整）三桶：自注意力 Σ B·W² 约 1/3.9，交叉注意力 Σ B·W·K 约 1/2.9。
CA_BUCKETS = ((8, 16), (16, 24), (8, 80))
# cand_attn_cross=False（没有交叉注意力，核心记录不进候选头）时只按候选数分桶（cand_attn_meta(cross=False)）：
# 地图步（候选 1–2、核心记录 ≈ 65）直接并进 W = 8 的桶，不再单开 (8, 80)；候选数 > 16 的步进尾桶。2026-12-03 run8_v2 剖析第 4 节
CA_BUCKETS_NOCROSS = (8, 16)


class CaTail(Mapping):
    """尾桶（cand_attn_meta 的 eager=True）的容器：只读映射，键与固定桶的字典相同（g["c_idx"]、g["W"]、g["eager"] …）。
    故意不是 dict（也不是 dict 的子类）：torch.compile 的 Dynamo 会把 dict（含子类）连同里面的张量一起展开成图的输入、按形状加守卫
    （0/1 特化、duck sizing 把尾桶的维度与固定桶的维度绑成相等），尾桶形状一变就重新编译——哪怕这些张量只交给 torch.compiler.disable 的函数。
    普通的用户对象 Dynamo 不展开：图里只按类型判断（isinstance），整个对象原样交给 PolicyValueNet._ca_stack_eager。
    batch_to 换设备时保持这个类型，batch_tensors 照样取出里面的张量（record_stream）。
    建第一个 CaTail 时（_install_ca_eager）才把 PolicyValueNet._ca_stack_eager 换成 torch.compiler.disable 包过的版本：
    torch.compiler.disable 会导入 torch._dynamo（≈ 1.1 秒），放在类定义上就让每个导入 model 的进程（采集、组批进程）都多付这笔；
    尾桶只出现在学习端 / search_kl 的组批里，且一定先由 cand_attn_meta 或 batch_to 建出 CaTail、才进编译过的前向。"""
    __slots__ = ("_d",)

    def __init__(self, d):
        self._d = dict(d)
        if not _CA_EAGER[0]:
            _install_ca_eager()

    def __reduce__(self):       # 跨进程传时也走 __init__（装好即时执行的尾桶路径）
        return (CaTail, (self._d,))

    def __getitem__(self, k):
        return self._d[k]

    def __iter__(self):
        return iter(self._d)

    def __len__(self):
        return len(self._d)

    def __repr__(self):
        return f"CaTail({self._d!r})"


def cand_attn_meta(core_idx: np.ndarray, core_mask: np.ndarray, cand_step: np.ndarray, cand_slot: np.ndarray, width: int,
                   cross: bool = True) -> dict:
    """候选注意力头（PolicyValueNet._cand_attn）的分桶下标，在组批线程里用 numpy 算好（2026-12-03）。
    原来整批按最宽的步铺成 [B, W, d] / [B, K + 1, d]（W 到 50–60、K 到 85+，只为 3% 的地图步），填充占八成以上。
    这里按每步的 (候选数, 核心记录数) 把步分进 CA_BUCKETS 的三个固定宽度的桶（按顺序取第一个装得下的），
    都装不下的极少数步（≈ 0.8%，如 n_cand = 194）进尾桶：宽度取本桶实际的最大值 (max n_cand, max(1, max n_core))、eager=True，
    学习端用即时执行算它（_ca_stack_eager，不进 torch.compile 的图），形状随批变化也不触发重新编译。没有候选的步不进任何桶。
    候选在桶里的位置按本步内的先后重排成 0..n−1（动作去重留下的 cand_slot 有空位）：候选之间的注意力与位置无关（没有位置编码），
    重排不改变结果；核心记录同样压到前缀（交叉注意力与键的顺序无关）。
    返回 {"ca_groups": [{c_idx, flat, core_idx, core_mask, B, W, K, eager}, ...]}（固定桶在前、按 CA_BUCKETS 的顺序，尾桶最后）：
    c_idx 为本桶候选在整批 [C] 里的下标，flat 为它们在 [B_b × W_b] 里的位置，core_idx / core_mask 为 [B_b, K_b]（填 0 / False），
    eager 为 Python bool（batch_to 原样带过）；尾桶本身装在 CaTail（只读映射，不是 dict，见其说明）里。width 只作检查（重排后的序号不超过它）。
    cross=False（网络的 cand_attn_cross 关，候选头不读核心记录）：只按候选数分进 CA_BUCKETS_NOCROSS 的宽度桶（n_core 不参与，地图步并进 W = 8 的桶），
    候选数 > 16 的步进尾桶（W = 本桶实际最大候选数）；各桶 core_idx / core_mask 为 None、K = 0（不建、不拷到显卡）。"""
    B = int(core_mask.shape[0])
    cs = np.asarray(cand_step, np.int64)
    sl = np.asarray(cand_slot, np.int64)
    C = int(cs.shape[0])
    groups: list = []
    if B == 0 or C == 0:
        return {"ca_groups": groups}
    n_cand = np.bincount(cs, minlength=B).astype(np.int64)
    off = np.zeros(B + 1, np.int64); off[1:] = np.cumsum(n_cand)
    if bool((cs[1:] >= cs[:-1]).all()):     # collate_ragged 组出的批：步号不减、步内按 cand_slot 递增 → 稠密序号就是步内先后
        rank = np.arange(C, dtype=np.int64) - off[cs]
    else:       # 一般情形：步内按原 cand_slot 排序后的先后
        order = np.lexsort((sl, cs))
        rank = np.empty(C, np.int64); rank[order] = np.arange(C, dtype=np.int64) - off[cs[order]]
    assert int(rank.max()) < max(int(width), 1), "cand_attn_meta: 本步候选数超过 width"
    if not cross:
        return {"ca_groups": _ca_groups_nocross(B, cs, n_cand, rank)}
    cm_all = np.asarray(core_mask, bool)
    K_all = int(cm_all.shape[1])
    # 核心记录是否都在前缀（collate_ragged 的布局）：每行第一个 False 之前全是 True；前缀长度之和等于 True 的总数 ⇔ 之后再没有 True。
    # argmin 找第一个 False 比按行计数（count_nonzero(axis=1)）快几倍（B = 4096、K = 80：≈ 25 μs 对 190 μs）
    if K_all:
        ff = np.argmin(cm_all, 1)
        n_pref = np.where(cm_all[:, 0] & (ff == 0), K_all, ff).astype(np.int64)      # 整行都是 True 时 argmin 给 0
        prefix = int(np.count_nonzero(cm_all)) == int(n_pref.sum())
        n_core = n_pref if prefix else np.count_nonzero(cm_all, axis=1).astype(np.int64)
    else:
        prefix, n_core = True, np.zeros(B, np.int64)
    # 每步的桶号：0..nb−1 为固定桶（第一个装得下的），nb 为尾桶，−1 为没有候选
    nb = len(CA_BUCKETS)
    bk = np.full(B, nb, np.int8)
    for j in range(nb - 1, -1, -1):        # 倒着写：前面的桶覆盖后面的，即取第一个装得下的
        w, k = CA_BUCKETS[j]
        bk[(n_cand <= w) & (n_core <= k)] = j
    bk[n_cand == 0] = -1
    cb = bk[cs]     # 每个候选行所在步的桶号（≥ 0）
    local = np.empty(B, np.int64)       # 每步在本桶里的序号
    for j in range(nb + 1):
        m = bk == j
        steps = np.flatnonzero(m)
        nB = int(steps.shape[0])
        if nB == 0:
            continue
        c_idx = np.flatnonzero(cb == j)
        if j < nb:
            Wb, Kb = CA_BUCKETS[j]
        else:       # 尾桶：按实际最大值铺满，不取整（即时执行，形状不进编译）
            Wb, Kb = int(n_cand[steps].max()), max(1, int(n_core[steps].max()))
        local[steps] = np.arange(nB, dtype=np.int64)
        flat = local[cs[c_idx]] * Wb + rank[c_idx]
        if prefix:      # 本桶的核心记录数都 ≤ K_b：前 K_b 列已含全部，掩码就是前缀
            kk = min(Kb, K_all)
            cm_b = np.arange(Kb) < n_core[steps][:, None]
            ci_b = np.zeros((nB, Kb), np.int64)
            if kk:
                np.multiply(core_idx[steps, :kk], cm_b[:, :kk], out=ci_b[:, :kk])      # 无效位置填 0（与压缩的路径相同）
        else:
            ci_b = np.zeros((nB, Kb), np.int64); cm_b = np.zeros((nB, Kb), bool)
            cm = cm_all[steps]
            rows, cols = np.nonzero(cm)
            dst = (np.cumsum(cm, 1) - 1)[rows, cols]
            ci_b[rows, dst] = core_idx[steps[rows], cols]; cm_b[rows, dst] = True
        g = {"c_idx": c_idx, "flat": flat, "core_idx": ci_b, "core_mask": cm_b, "B": nB, "W": int(Wb), "K": int(Kb), "eager": j == nb}
        groups.append(CaTail(g) if j == nb else g)
    return {"ca_groups": groups}


def _ca_groups_nocross(B: int, cs: np.ndarray, n_cand: np.ndarray, rank: np.ndarray) -> list:
    """cand_attn_meta(cross=False) 的分桶：每步按候选数取 CA_BUCKETS_NOCROSS 里第一个装得下的宽度，都装不下进尾桶（W = 实际最大值）。
    没有候选的步不进任何桶；core_idx / core_mask 为 None、K = 0。键与 cross 的桶相同（_ca_group 照常读）。"""
    nb = len(CA_BUCKETS_NOCROSS)
    bk = np.full(B, nb, np.int8)
    for j in range(nb - 1, -1, -1):        # 倒着写：前面的桶覆盖后面的，即取第一个装得下的
        bk[n_cand <= CA_BUCKETS_NOCROSS[j]] = j
    bk[n_cand == 0] = -1
    cb = bk[cs]
    local = np.empty(B, np.int64)
    groups: list = []
    for j in range(nb + 1):
        steps = np.flatnonzero(bk == j)
        nB = int(steps.shape[0])
        if nB == 0:
            continue
        c_idx = np.flatnonzero(cb == j)
        Wb = CA_BUCKETS_NOCROSS[j] if j < nb else int(n_cand[steps].max())
        local[steps] = np.arange(nB, dtype=np.int64)
        flat = local[cs[c_idx]] * Wb + rank[c_idx]
        g = {"c_idx": c_idx, "flat": flat, "core_idx": None, "core_mask": None, "B": nB, "W": int(Wb), "K": 0, "eager": j == nb}
        groups.append(CaTail(g) if j == nb else g)
    return groups


def packed_learner_layout(batch, cross):
    """Keep grouped attention metadata out of the packed forward's Dynamo guards."""
    batch.pop("groups")
    # (n, 0) carries the exact size into Dynamo without transferring any data.
    def shape_ref(n):
        if torch.is_tensor(batch["core_idx"]):
            return batch["core_idx"].new_empty((n, 0), dtype=torch.uint8)
        return np.empty((n, 0), dtype=np.uint8)

    # Dynamo specializes sizes zero and one even under dynamic=True. Route padding
    # for sparse privileged observations into an extra, discarded value row.
    if batch.get("priv_enc") is not None and batch["tok_ints"].shape[0]:
        batch["priv_scratch"] = True
        for name, steps in (("priv_enc", "priv_enc_step"), ("roll_tok", "roll_step")):
            missing = 2 - len(batch[name])
            if missing <= 0:
                continue
            for key, fill in ((name, 0), (steps, len(batch["core_idx"]))):
                a = batch[key]
                size = (missing, *a.shape[1:])
                if torch.is_tensor(a):
                    batch[key] = torch.cat((a, a.new_full(size, fill)))
                else:
                    batch[key] = np.concatenate((a, np.full(size, fill, dtype=a.dtype)))

    batch["width_ref"] = shape_ref(batch["width"])
    if batch.get("ca_dense_W") is not None:
        batch["dense_width_ref"] = shape_ref(batch.pop("ca_dense_W"))
    if batch.get("mem_W") is not None:      # V4-A 메모리 깔개 폭(Dynamo가 정수로 특수화하지 않게 모양으로 넘기고 정수 키 제거)
        batch["mem_width_ref"] = shape_ref(batch.pop("mem_W"))
    for prefix in ("upk", "pk"):
        key = prefix + "_max"
        if key in batch:
            batch[key + "_ref"] = shape_ref(batch[key])
    if "ca_groups" in batch:
        fixed = {}
        tail = None
        for group in batch["ca_groups"]:
            if isinstance(group, CaTail):
                tail = group
            else:
                fixed[group["W"], group["K"]] = group
        widths = CA_BUCKETS if cross else [(w, 0) for w in CA_BUCKETS_NOCROSS]
        groups = [fixed.get(key) for key in widths]
        if cross or not batch["cand_step"].shape[0]:
            batch["ca_groups"] = [dict(g, b_ref=shape_ref(g["B"])) if g is not None else None for g in groups]
            batch["ca_tail"] = tail if tail is not None else CaTail({})
        else:
            # Reserve two scratch candidate indices. Empty and singleton buckets then
            # have the same structure as populated buckets without touching real scores.
            C = batch["cand_step"].shape[0]

            def normalized(group, width):
                indices = batch["cand_step"][:0] if group is None else group["c_idx"]
                flat = indices if group is None else group["flat"]
                rows = 0 if group is None else group["B"]
                missing = max(0, 2 - len(indices))
                if missing:
                    extra = (torch.arange(missing, device=indices.device) if torch.is_tensor(indices)
                             else np.arange(missing, dtype=np.int64))
                    cat = torch.cat if torch.is_tensor(indices) else np.concatenate
                    indices = cat((indices, C + extra))
                    flat = cat((flat, rows * width + extra))
                    rows += 1
                return {"c_idx": indices, "flat": flat, "core_idx": None, "core_mask": None,
                        "b_ref": shape_ref(max(rows, 2)), "W": width}

            batch["ca_groups"] = [normalized(group, w) for group, (w, _) in zip(groups, widths)]
            w = tail["W"] if tail is not None else CA_BUCKETS_NOCROSS[-1] + 1
            batch["ca_tail"] = dict(normalized(tail, w), w_ref=shape_ref(w))


def batch_to(k: str, v, conv, kind=np.ndarray):
    """组批字典的一项换设备：kind 类型的数组（组批线程里是 numpy 数组，已在锁页内存里的批是张量）→ conv(v)；
    "groups" 为 [(下标, 宽), ...]；"ca_groups" 为 [{名: 数组或整数}, ...]（cand_attn_meta；尾桶保持 CaTail 类型，eager 等 Python 值原样）；
    其余（整数、字符串、None 等）原样。"""
    if isinstance(v, kind):
        t = conv(v)
        if k in ("width_ref", "pk_max_ref", "upk_max_ref", "b_ref", "w_ref", "mem_width_ref") and torch.is_tensor(t):
            # Equal sizes in the first batch need not stay equal in the next.
            torch._dynamo.maybe_mark_dynamic(t, 0)
        return t
    if k == "groups":
        return [(conv(i), kg) for i, kg in v]
    if k == "ca_tail":
        if v is None:
            return None
        return type(v)({kk: batch_to(kk, vv, conv, kind) for kk, vv in v.items()})
    if k == "ca_groups":
        return [None if g is None else (CaTail if isinstance(g, CaTail) else dict)({kk: batch_to(kk, vv, conv, kind) for kk, vv in g.items()}) for g in v]
    return v


def batch_tensors(v):
    """batch_to 结果里一项所含的张量（record_stream 用）。"""
    if torch.is_tensor(v):
        yield v
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from batch_tensors(x)
    elif isinstance(v, (dict, CaTail)):
        for x in v.values():
            yield from batch_tensors(x)


# ================================================================================================ 동결 구역 시작(설계서 4.3절 등급 C)
# _mha · CandAttnBlock · XRead · PolicyValueNet · 토큰 종류 상수 · _split_v* · _split · _zero_sum. 주석 외 변경 금지(tests/test_frozen_zone.py)
def _mha(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, heads: int) -> torch.Tensor:
    """多头注意力：q [B, Lq, d]，k、v [B, Lk, d]，bias 为可广播到 [B, H, Lq, Lk] 的加性偏置（与 q 同类型）。"""
    B, Lq, d = q.shape
    dh = d // heads
    q, k, v = (t.reshape(B, t.shape[1], heads, dh).transpose(1, 2) for t in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
    return o.transpose(1, 2).reshape(B, Lq, d)


class CandAttnBlock(nn.Module):
    """候选注意力头的一个 Pre-LN 块（ModelConfig.cand_attn）：候选之间的自注意力 → 候选到核心记录上下文的交叉注意力（cross 时）→ 前馈，各自残差。"""

    def __init__(self, d: int, heads: int, cross: bool):
        super().__init__()
        if d % heads:
            raise ValueError(f"cand_attn_heads={heads} 不整除 d={d}")
        self.heads = heads
        self.n1, self.qkv, self.o1 = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.cross = cross
        if cross:
            self.n2, self.q2, self.kv2, self.o2 = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.n3, self.ff1, self.ff2 = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, x, self_bias, kv=None, cross_bias=None, has_core=None):
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        x = x + self.o1(_mha(q, k, v, self_bias, self.heads))
        if self.cross:
            k2, v2 = self.kv2(kv).chunk(2, -1)
            o = self.o2(_mha(self.q2(self.n2(x)), k2, v2, cross_bias, self.heads))
            x = x + o * has_core.to(o.dtype)
        return x + self.ff2(F.gelu(self.ff1(self.n3(x))))


class XRead(nn.Module):
    """V4-A 메모리 읽기 블록(ModelConfig.xmem_attn): 활성 토큰 → 단계 메모리 교차 주의의 잔차 증분.
    질의 투영만 블록마다 따로 두고 K·V는 PolicyValueNet.xm_kv가 한 번 계산해 모든 블록이 공유한다.
    x [N, L, d], k·v [N, H, Wk, dh], bias [N, 1, 1, Wk](유효 0, 무효 −inf; 첫 키는 항상 유효한 null) → [N, L, d]."""

    def __init__(self, d: int, heads: int, gate_init: float):
        super().__init__()
        self.heads = heads
        self.nq, self.q, self.o = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, d)
        self.gate = nn.Parameter(torch.full((d,), float(gate_init)))

    def forward(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        N, L, d = x.shape
        q = self.q(self.nq(x)).view(N, L, self.heads, d // self.heads).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=bias.to(q.dtype))
        return self.o(o.transpose(1, 2).reshape(N, L, d)) * self.gate.to(q.dtype)

    def forward_packed(self, x: torch.Tensor, offsets: torch.Tensor, k_nt: torch.Tensor, v_nt: torch.Tensor,
                       min_len: int | None, max_len: int | None) -> torch.Tensor:
        """T1-1 jagged XRead: 패킹 활성 토큰 [T, d] → 패킹 메모리 중첩 텐서 (k_nt, v_nt) 교차 주의(패딩·마스크 0)."""
        T, d = x.shape
        q = self.q(self.nq(x)).view(T, self.heads, d // self.heads)
        q = torch.nested.nested_tensor_from_jagged(q, offsets, min_seqlen=min_len, max_seqlen=max_len).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k_nt, v_nt).transpose(1, 2).values().reshape(T, d)
        return self.o(o) * self.gate.to(x.dtype)


class CharacterAdapter(nn.Module):
    """프레임별로 한 블록만 활성화하고 같은 마스크를 모든 층에서 재사용한다."""

    def __init__(self, d, layers, width):
        super().__init__()
        n = len(CHARACTERS)
        self.norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.down = nn.ModuleList(nn.Linear(d, n * width) for _ in range(layers))
        self.up = nn.ModuleList(nn.Linear(n * width, d, bias=False) for _ in range(layers))
        for proj in self.up:
            nn.init.zeros_(proj.weight)
        mask = F.pad(torch.eye(n), (0, 0, 1, 0)).repeat_interleave(width, dim=1)
        self.register_buffer("mask", mask, persistent=False)

    def routing(self, b, lut, seg=None):
        # 전역 기록은 프레임 순서다. StaticBatch는 glob_tok을 S까지 채우며
        # 실제 프레임 뒤의 항목은 ID가 0인 더미 토큰 S를 가리킨다.
        glob = b["glob_tok"][:b["core_idx"].shape[0]]
        ids = b["tok_ints"][:, 1].index_select(0, glob)
        cid = lut.index_select(0, torch.where((ids >= 0) & (ids < lut.shape[0]), ids, 0))
        # 작은 표를 한 번만 변환해 각 층에서 큰 토큰 마스크를 복사하지 않는다.
        device = lut.device.type
        table = self.mask.to(torch.get_autocast_dtype(device)) if torch.is_autocast_enabled(device) else self.mask
        return F.embedding(cid[:, None] if seg is None else cid.index_select(0, seg), table)

    def forward(self, x, i, mask):
        h = F.relu(self.down[i](self.norm[i](x)))
        return x + self.up[i](h * mask)


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        sid = cfg.shared_id_emb     # V4-B 공유 ID 표: 어휘 표 10개를 만들지 않고(None) sid_emb + sid_gain으로 대신한다(_vemb)
        self.id_emb = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.aux_emb = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.kind_emb = nn.Embedding(cfg.n_kinds, d)
        self.zone_emb = nn.Embedding(cfg.n_zones, d)
        self.feat = nn.Linear(16, d)
        self.pool_emb = nn.Parameter(torch.zeros(N_POOLS, d))
        self.dec_emb = nn.Embedding(cfg.n_decisions, d)
        self.mode_emb = nn.Embedding(cfg.n_modes, d)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff_mult * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.act_emb = nn.Embedding(cfg.n_actions, d)
        self.cand_id_emb = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.cand_feat = nn.Linear(4, d)
        self.none_ref = nn.Parameter(torch.zeros(d))
        self.cand_mlp = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        self.priv_proj = nn.Linear(d, d)
        self.value_mlp = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        # 放在最后注册：旧检查点的参数顺序不变，学习进程据此给它单独一个优化器参数组
        self.phi_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # 局外决策的候选打分头与价值头（结构与战斗的相同，便于从旧检查点复制初始化）
        self.cand_mlp_m = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        self.value_mlp_m = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        # 本幕 Boss（及第二个 Boss）的嵌入，加到全局记录上（编码前，所有记录都能注意到）。清零初始化：
        # 刚加上时网络输出与没有它时完全一样，之后靠梯度慢慢学会按 Boss 调整
        self.boss_emb = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        if not sid:
            nn.init.zeros_(self.boss_emb.weight)
        # 第二个 Boss 另加一张表（决策记录 183）：两场 Boss 共用 boss_emb 求和时交换顺序编码不变；清零初始化，上线时输出不变
        self.boss2_emb = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        if not sid:
            nn.init.zeros_(self.boss2_emb.weight)
        # 招式预告（观测格式版本 3）：记录嵌入经 MLP 加到所属怪物上，不进注意力。最后一层清零：刚加上时输出与没有它时完全一样
        self.move_in = nn.Linear(d, d)
        self.move_out = nn.Linear(d, d)
        nn.init.zeros_(self.move_out.weight); nn.init.zeros_(self.move_out.bias)
        # 观测格式版本 9（2026-10-27）：记录特征 16–19（手牌预览后的伤害、格挡，奇巧、永恒；全局为问号房与药水掉落几率）、
        # 候选特征 4–7（出牌对目标的伤害、段数、总伤害、能否打死）各用一层单独的线性映射，清零初始化：刚加上时输出与版本 8 完全一样
        self.feat_x = nn.Linear(4, d, bias=False)
        self.cand_feat_x = nn.Linear(4, d, bias=False)
        nn.init.zeros_(self.feat_x.weight); nn.init.zeros_(self.cand_feat_x.weight)
        # 内容先验（content.py）：每个词表 ID 一行固定的静态属性特征，经清零初始化的线性映射加到记录的 ID 和附加 ID 上
        names, table = content_table(cfg.vocab_size, enchant=cfg.content_enchant, upgrade=cfg.content_upgrade)
        self.content_names = tuple(names)       # 特征名：随检查点保存（content_names），换游戏版本时按名字对齐 content_proj 的列（content.remap_columns）
        self.register_buffer("content_table", torch.from_numpy(table), persistent=False)
        self.content_proj = nn.Linear(len(names), d, bias=False)
        nn.init.zeros_(self.content_proj.weight)
        # 观测格式版本 10：生物记录的特征 16–19（回合结束预演：被动预计伤害、剩余生命加格挡、本回合最多还能打多少、能否杀掉；
        # 玩家为预计格挡与预计掉血）用单独的清零线性映射，不和卡牌、全局共用 feat_x
        self.feat_c = nn.Linear(4, d, bias=False)
        nn.init.zeros_(self.feat_c.weight)
        # 汇总槽的张数（2026-10-27 起）：平均之后丢了“几张”，按 log(1 + 张数) 乘各槽自己的向量加回去；清零初始化，上线时输出不变
        self.pool_n = nn.Parameter(torch.zeros(N_POOLS, d))
        # 观测格式版本 11 的特权信息（只进价值头，策略的输出与它无关；引擎只在训练采集时给，决策记录 161）：
        # 本幕预抽的下一场普通战、精英战（全局记录的特权特征 0、1，遭遇词表 ID），怪物下一次抽签推演出的招式（招式记录特权特征 0 为 1 的那条）。
        # 按词表 ID 查 id_emb 后各经一层清零的线性映射加到价值头的特权汇总上：刚加上时价值输出与版本 10 完全一样
        self.priv_enc = nn.Linear(2 * d, d, bias=False)
        nn.init.zeros_(self.priv_enc.weight)
        self.priv_roll = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.priv_roll.weight)
        # 观测格式版本 11 的新特征（能力 2 界面数值、招式 14 塞牌张数、玩家 18–19 手牌自伤与额外格挡、战斗计数记录全部特征）：
        # 单独一层清零的线性映射，原来共用的 feat / feat_x / feat_c 看到的这些位置仍为 0
        self.feat_v11 = nn.Linear(20, d, bias=False)
        nn.init.zeros_(self.feat_v11.weight)
        # 观测格式版本 13 的新特征（玩家战斗计数 13–18：最坏情况的预计掉血、靠随机目标才打得死的敌人数、充能球挤出与循环；路线摘要 16–19：
        # 到休息处、商店的距离，下一个休息处之前最少的精英与战斗）：单独一层清零的线性映射，上线时输出与版本 12 相同
        self.feat_v13 = nn.Linear(20, d, bias=False)
        nn.init.zeros_(self.feat_v13.weight)
        # 观测格式版本 14（决策记录 185）：遗物 3–7、战斗计数 19 的新特征单独一个清零映射（feat_v13 的这几列已被别的记录类型练过）；
        # 本幕遭遇历史加到全局记录上：场数走清零映射，最近一场普通战、精英战各一张清零的嵌入表。上线时输出不变
        self.feat_v14 = nn.Linear(20, d, bias=False)
        nn.init.zeros_(self.feat_v14.weight)
        self.hist_lin = nn.Linear(3, d, bias=False)
        nn.init.zeros_(self.hist_lin.weight)
        self.hist_n_emb = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.hist_e_emb = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        if not sid:
            nn.init.zeros_(self.hist_n_emb.weight); nn.init.zeros_(self.hist_e_emb.weight)
        # 观测格式版本 15（决策记录 194）：充能球记录 3（回合结束被动结算几次，镀金缆线）走单独的清零映射；
        # 全局记录加本幕已打赢、还要打的 Boss 数（头部 24、25，连打练习与整局对齐），也是清零映射。上线时输出不变
        self.feat_v15 = nn.Linear(20, d, bias=False)
        nn.init.zeros_(self.feat_v15.weight)
        self.stage_lin = nn.Linear(2, d, bias=False)
        nn.init.zeros_(self.stage_lin.weight)
        # 占卜（版本 15）：棋盘格子记录 16–19（物品大小、还剩几格、还没露面的物品清单）走 feat_v15；
        # 占卜候选的 4–7（挖到已露面好物品几格、能挖开几件、诅咒、预计挖到还没露面的物品几格）走单独的清零映射（cand_feat_x 的这几列是出牌伤害练出来的）
        self.cand_feat_v15 = nn.Linear(4, d, bias=False)
        nn.init.zeros_(self.cand_feat_v15.weight)
        # 出怪池（版本 15）：每种遭遇三张清零的嵌入表，分别乘“下一场是它的概率”“还在这一轮的袋子里”“本幕打过几次”，加到全局记录上
        self.enc_next = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.enc_bag = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.enc_seen = None if sid else nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        if not sid:
            for m in (self.enc_next, self.enc_bag, self.enc_seen):
                nn.init.zeros_(m.weight)
        # 观测格式版本 16（cfg.obs_v16 打开时才建，全部清零初始化，上线时输出不变）：
        # draw_lin 全局记录上的出牌途中能否抽牌、手牌空位（决策记录 204）；feat_v16 选项记录的 12–14（药水的未来的牌型与稀有度、
        # 休息前确定的回血与这次休息实际多出的入场生命）；cand_feat_v16 购买候选的 4–7（会员卡折后价、是不是会员卡、店里在卖会员卡）；
        # gain_gate 遗物交换商换回的遗物：借用遗物的身份嵌入 aux_emb，按元素乘这个清零的门控加到选项记录上（决策记录 205）
        if cfg.obs_v16:
            self.draw_lin = nn.Linear(2, d, bias=False)
            self.feat_v16 = nn.Linear(3, d, bias=False)
            self.cand_feat_v16 = nn.Linear(4, d, bias=False)
            self.gain_gate = nn.Parameter(torch.zeros(d))
            for m in (self.draw_lin, self.feat_v16, self.cand_feat_v16):
                nn.init.zeros_(m.weight)
        # 观测格式版本 17（cfg.obs_v17 打开时才建，全部清零初始化，上线时输出不变；决策记录 209）：shop_lin 全局记录上的商店删牌次数与下一次价格；
        # pw_order 能力记录的特征 7（在所属生物能力列表里的先后，原映射里拿掉）；ret_gate 回手资格记录（CARDMOD:RETURN_NEXT_TURN，能力类、特征 19 为 1）
        # 加到所属卡牌之前按元素乘这个清零的门控
        if cfg.obs_v17:
            self.shop_lin = nn.Linear(2, d, bias=False)
            self.pw_order = nn.Linear(1, d, bias=False)
            self.ret_gate = nn.Parameter(torch.zeros(d))
            for m in (self.shop_lin, self.pw_order):
                nn.init.zeros_(m.weight)
        # 观测格式版本 18（cfg.obs_v18，决策记录 210）：v18_lin 全局记录上的还没领的卡牌奖励个数、下回合抽牌张数；map_v18 地图节点的 16–18
        # （问号房实际概率，原映射里拿掉）；bridge_gate 滑脚木桥重抽候选池记录（CARDMOD:BRIDGE_POOL，能力类、特征 18 为 1）加到所属卡牌之前乘的门控
        if cfg.obs_v18:
            self.v18_lin = nn.Linear(2, d, bias=False)
            self.map_v18 = nn.Linear(3, d, bias=False)
            self.bridge_gate = nn.Parameter(torch.zeros(d))
            for m in (self.v18_lin, self.map_v18):
                nn.init.zeros_(m.weight)
        # 观测格式版本 19（cfg.obs_v19，决策记录 227）：cand_v19 候选特征 8–11；v19_lin 全局记录上的头部 32、33；
        # shop_gate 商店里买不起的商品记录（能力类、特征 17 为 1，挂在全局记录上）加到全局记录之前乘的门控；
        # feat_v19 事件选项记录的 8–11、16–19（整个事件的 DynamicVars，游戏界面并进选项说明的那些数）
        if cfg.obs_v19:
            self.cand_v19 = nn.Linear(4, d, bias=False)
            self.v19_lin = nn.Linear(2, d, bias=False)
            self.shop_gate = nn.Parameter(torch.zeros(d))
            self.feat_v19 = nn.Linear(8, d, bias=False)
            for m in (self.cand_v19, self.v19_lin, self.feat_v19):
                nn.init.zeros_(m.weight)
        # 观测格式版本 26（cfg.obs_v26）：候选特征 12、13，清零初始化
        if cfg.obs_v26:
            self.cand_v26 = nn.Linear(2, d, bias=False)
            nn.init.zeros_(self.cand_v26.weight)
        # 观测格式版本 27（cfg.obs_v27）：记录特征 20、21（手牌的标黄、标红），清零初始化
        if cfg.obs_v27:
            self.feat_v27 = nn.Linear(2, d, bias=False)
            nn.init.zeros_(self.feat_v27.weight)
        # 汇总之前先让身份与属性交互（2026-10-29，决策记录 181）：记录嵌入是身份、附魔、数值映射直接相加的线性组合，
        # 能力加到生物上、牌堆和遗物求平均之后，“哪张牌带哪个附魔、哪种能力几层”就分不出来了（交换两张牌的附魔、两种能力的层数，汇总结果不变）。
        # 能力（含卡牌的苦痛）加到所属记录之前、进汇总槽之前各过一层小网络（残差，输出层清零初始化：上线时输出不变）
        self.bind_pw_in, self.bind_pw_out = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.bind_pool_in, self.bind_pool_out = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        for m in (self.bind_pw_out, self.bind_pool_out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # 整局预生成内容（决策记录 259，只进价值头）：每条记录用自己的一张小嵌入表（不碰策略用的 id_emb）加位置编码，过一层小网络后按步平均，
        # 再经清零的线性映射加到价值头的特权汇总上：刚加上时价值输出与没有它时完全一样。放在最后注册，旧检查点的参数顺序不变
        if cfg.future_content:
            self.fut_emb = nn.Embedding(cfg.vocab_size, 64, padding_idx=0)
            self.fut_slot = nn.Embedding(FUT_CODES, 32)
            self.fut_in = nn.Linear(96, d)
            self.fut_out = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.fut_out.weight)
        # 预知记录（决策记录 280，只进价值头）：做法同整局预生成内容——自己的小嵌入表、类别与先后、子类，过一层小网络后按步平均，
        # 再经清零的线性映射加到价值头的特权汇总上
        if cfg.oracle:
            self.orc_emb = nn.Embedding(cfg.vocab_size, 64, padding_idx=0)
            self.orc_slot = nn.Embedding(ORC_SLOTS, 32)
            self.orc_sub = nn.Embedding(ORC_SUBS, 16)
            self.orc_in = nn.Linear(112, d)
            self.orc_out = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.orc_out.weight)
        # 分类价值头（决策记录 261）：战斗、局外各一个，结构同数值价值头、输出 hl_bins 个对数几率；隐层在载入旧检查点时从数值头复制（load_state），
        # 输出层清零（均匀分布）。名字以 value_ 开头：价值探针的共享梯度不算它们
        if cfg.value_hl:
            K = cfg.hl_bins
            self.value_hl = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, K))
            self.value_hl_m = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, K))
            for m in (self.value_hl, self.value_hl_m):
                nn.init.zeros_(m[2].weight); nn.init.zeros_(m[2].bias)
            edges = torch.linspace(cfg.hl_min, cfg.hl_max, K + 1)
            self.register_buffer("hl_edges", edges, persistent=False)
            self.register_buffer("hl_centers", (edges[:-1] + edges[1:]) / 2, persistent=False)
            self.register_buffer("hl_beta", torch.zeros(()))     # 进检查点、随权重发给采集进程；不进滑动平均（train.py）
        if cfg.combat_aux:
            self.value_aux = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2))
        if cfg.future_head:     # 候选条件化的未来读数头（见 ModelConfig.future_head）
            self.fh_pred = nn.Sequential(nn.Linear(4 * d, d // 2), nn.GELU(), nn.Linear(d // 2, cfg.fh_dims))
            self.fh_res = nn.Sequential(nn.Linear(cfg.fh_dims, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.fh_res[2].weight); nn.init.zeros_(self.fh_res[2].bias)
        if cfg.obs_v29:         # 格式 29 的新列（见 ModelConfig.obs_v29）：清零初始化，学习端单独成组、不交给 Muon（muon.select 按名字排除 _v29）
            self.feat_v29 = nn.Linear(V29_TF * V29_KINDS, d)
            self.cand_v29 = nn.Linear(2 * V29_CF, d)
            for m in (self.feat_v29, self.cand_v29):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        if cfg.recycle:         # 回灌（见 ModelConfig.recycle）：四个清零初始化的线性层（输入只有 4–6 维，不交给 Muon）
            self.rcy_a, self.rcy_b, self.rcy_c = nn.Linear(RCY_C, d), nn.Linear(RCY_C, d), nn.Linear(RCY_C, d)
            self.rcy_p = nn.Linear(RCY_S, d)
            for m in (self.rcy_a, self.rcy_b, self.rcy_c, self.rcy_p):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # 局外帧扩展注意力（决策记录 262）：类型 16–19 的类型嵌入（小随机初始化）；组批默认值跟着配置走，前向时再核对
        if cfg.macro_attend:
            self.kind_x = nn.Embedding(4, d)
            nn.init.normal_(self.kind_x.weight, std=0.02)
        # 候选之间的注意力头（见 ModelConfig.cand_attn）：放在最后注册，旧检查点的参数顺序与建网时其余层的随机初值都不变
        if cfg.cand_attn:
            self.ca_in = nn.Linear(4 * d, d)
            self.ca_blocks = nn.ModuleList([CandAttnBlock(d, cfg.cand_attn_heads, cfg.cand_attn_cross) for _ in range(cfg.cand_attn_layers)])
            self.ca_norm = nn.LayerNorm(d)
            self.ca_out, self.ca_out_m = nn.Linear(d, 1), nn.Linear(d, 1)
            for m in (self.ca_out, self.ca_out_m):      # 清零初始化：上线时候选打分逐位不变
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # 架构 1（见 ModelConfig.unified_cand）：候选记录的输入映射、类型嵌入、去重倍数嵌入（清零）。放在最后注册，旧配置的参数顺序与随机初值都不变
        if cfg.unified_cand:
            self.uc_in = nn.Linear(3 * d, d)
            self.uc_type_emb = nn.Parameter(torch.empty(d))
            nn.init.normal_(self.uc_type_emb, std=0.02)
            self.uc_mult_emb = nn.Parameter(torch.zeros(d))
        # 架构 2（见 ModelConfig.cand_edge_bias）：成对关系特征 7 维 → 每头一个偏置；最后一层清零，上线时偏置恒为 0
        if cfg.cand_attn and cfg.cand_edge_bias:
            self.ca_edge_mlp = nn.Sequential(nn.Linear(7, 16), nn.GELU(), nn.Linear(16, cfg.cand_attn_heads))
            nn.init.zeros_(self.ca_edge_mlp[2].weight); nn.init.zeros_(self.ca_edge_mlp[2].bias)
        if cfg.public_value_head:
            self.value_pub = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
            if cfg.public_value_hl and cfg.value_hl:
                self.value_pub_hl = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, cfg.hl_bins))
        # ---- v4 층(모두 플래그 뒤, 맨 끝에 등록: 끈 설정의 파라미터 순서와 난수 초기값은 그대로)
        if cfg.shared_id_emb:       # V4-B 공유 ID 표 + 역할 gain(ID_ROLES 순서)
            if cfg.shared_id_rows < 2 or cfg.shared_id_rows > cfg.vocab_size:
                raise ValueError(f"shared_id_rows={cfg.shared_id_rows}는 2 이상 vocab_size={cfg.vocab_size} 이하여야 합니다")
            self.sid_emb = nn.Embedding(cfg.shared_id_rows, d, padding_idx=0)
            self.sid_gain = nn.Parameter(torch.ones(len(ID_ROLES), d))
        if cfg.typed_stem:          # V4-B 유형별 수치 스템 + PLE(_typed_stem, _cand_stem)
            H = cfg.stem_hidden
            self.ts_in = nn.Linear(STEM_TYPES * STEM_F, H)
            self.ts_out = nn.Linear(H, d)
            n_bins = len(PLE_EDGES) - 1
            self.ts_ple = nn.Linear(len(PLE_TOK_COLS) * len(PLE_TOK_COLS[0]) * n_bins, d)
            self.ts_cple = nn.Linear(len(PLE_CAND_COLS) * len(PLE_CAND_COLS[0]) * n_bins, d)
            e_sq = torch.tensor([float(np.sign(x) * np.log1p(abs(x))) for x in PLE_EDGES])      # features.squash와 같은 변환
            self.register_buffer("ple_lo", e_sq[:-1].clone(), persistent=False)
            self.register_buffer("ple_w", (e_sq[1:] - e_sq[:-1]).clone(), persistent=False)
            self.register_buffer("ple_tok_cols", torch.tensor(PLE_TOK_COLS, dtype=torch.long), persistent=False)
            self.register_buffer("ple_cand_cols", torch.tensor(PLE_CAND_COLS, dtype=torch.long), persistent=False)
        if cfg.xmem_attn:           # V4-A 교차 주의 메모리
            layers = tuple(int(i) for i in cfg.xmem_layers)
            if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= cfg.layers:
                raise ValueError(f"xmem_layers={cfg.xmem_layers}는 0..{cfg.layers - 1} 범위의 서로 다른 층 번호여야 합니다")
            self._xm_slot = {i: j for j, i in enumerate(layers)}       # 층 번호 → xm_read 번호
            self.xm_role = nn.Embedding(XM_ROLES, d)
            self.xm_owner = nn.Embedding(XM_OWNERS, d)
            self.xm_sub = nn.Embedding(XM_SUBS, d)
            for m in (self.xm_role, self.xm_owner, self.xm_sub):
                nn.init.normal_(m.weight, std=0.02)
            self.xm_null = nn.Parameter(torch.empty(d))
            nn.init.normal_(self.xm_null, std=0.02)
            self.xm_norm = nn.LayerNorm(d)
            self.xm_kv = nn.Linear(d, 2 * d)
            self.xm_read = nn.ModuleList([XRead(d, cfg.heads, cfg.xmem_gate_init) for _ in layers])
        else:
            self._xm_slot = {}
        if cfg.survival_head:       # 전용 학습 단계에서는 두 모드 모두 g를 분리한다.
            self.surv_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, SURV_MILESTONES + SURV_BINS))
        if cfg.domain_calc:         # Proposal 3 도메인 계산기(맨 끝 등록, 0 초기화, 생성 중 난수 상태 보존)
            self.dc = _dc.DomainCalcProj(d)
        if cfg.tactical_calc:       # Rust 전술 계산기(dc 뒤 맨 끝 등록: state_dict 키 순서 보존, 0 초기화, 생성 중 난수 상태 보존)
            if cfg.tactical_calc not in (1, 2, 3):
                raise ValueError(f"tactical_calc 는 0(꺼짐) 또는 스키마 1·2·3 이다(받은 값 {cfg.tactical_calc!r})")
            self.tc = _tc.TacticalCalcProj(d, ver=cfg.tactical_calc)
        if cfg.survival_mode not in ("softmax", "hazard"):
            raise ValueError(f"survival_mode={cfg.survival_mode!r}")
        if cfg.survival_head and cfg.survival_mode == "hazard":
            reset_hazard(self)
        if cfg.combat_hp_dist and cfg.hp_dist_bins < 2:
            raise ValueError(f"hp_dist_bins={cfg.hp_dist_bins}는 2 이상이어야 한다(사망 칸 + 생존 칸)")
        if cfg.combat_aux_v5 or cfg.cand_room_head or (cfg.survival_head and cfg.survival_split_ooc) or cfg.combat_hp_dist:
            # 새 헤드 생성이 뒤에서 초기화되는 모듈의 난수열을 바꾸지 않게 한다.
            with torch.random.fork_rng(devices=[]):
                if cfg.combat_aux_v5:
                    self.value_aux_v5 = _risk_head(d, 2)
                if cfg.cand_room_head:
                    self.cand_room = _risk_head(2 * d, 4)
                if cfg.survival_head and cfg.survival_split_ooc:
                    self.surv_head_m = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, SURV_MILESTONES + SURV_BINS))
                    self.surv_head_m.load_state_dict(self.surv_head.state_dict())
                if cfg.combat_hp_dist:
                    self.hp_dist_head = _risk_head(d, cfg.hp_dist_bins)
        _features.ATTEND = cfg.macro_attend
        _features.XMEM = cfg.xmem_attn
        _features.DOMAIN_CALC = cfg.domain_calc
        _features.TACTICAL_CALC = bool(cfg.tactical_calc)
        # 学习端提速（2026-10-27，决策记录 144；离线测速见 tools/learner_bench.py、决策记录 141）：fast=True 时注意力改为“打包变长”
        # （所有样本的记录首尾相接，逐记录的层一次算完，注意力用嵌套张量的 SDPA，不分组、不填充），按下标取行改用 index_select
        # （反向是 index_add，不走按下标排序的 indexing_backward）。与原实现数学等价（fp32 下输出差约 1e-5），只在显卡上生效。
        # 不是参数，不进检查点；学习进程按 cfg.learner_fast 打开，采集、评测仍用原实现
        self.fast = False
        if type(cfg.char_adapter) is not int or cfg.char_adapter < 0:
            raise ValueError("char_adapter must be a nonnegative integer")
        if cfg.char_adapter:
            with torch.random.fork_rng(devices=[]):
                self.cx = CharacterAdapter(d, cfg.layers, cfg.char_adapter)
                self.register_buffer("char_lut", character_lut(cfg.vocab_size), persistent=False)

    def _take(self, t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """按下标取行：fast 时用 index_select，否则用下标取值（两者结果相同，反向的实现不同）。"""
        return torch.index_select(t, 0, idx) if self.fast else t[idx]

    # ---------------------------------------------------------------- v4 보조 함수

    def _vemb(self, role: str, ids: torch.Tensor) -> torch.Tensor:
        """어휘 ID 임베딩(role은 ID_ROLES의 기존 표 이름). 공유 ID 표(shared_id_emb)가 꺼져 있으면 그 표를 그대로 부른다(기존과 같은 연산).
        켜져 있으면 sid_emb[id] ⊙ sid_gain[역할]; shared_id_rows 이상인 ID는 <unk>로 접는다."""
        if not self.cfg.shared_id_emb:
            return getattr(self, role)(ids)
        ids = torch.where(ids < self.cfg.shared_id_rows, ids, torch.full_like(ids, UNK_ID))
        return self.sid_emb(ids) * self.sid_gain[ID_ROLES.index(role)]

    def _ple(self, x: torch.Tensor) -> torch.Tensor:
        """조각 선형 인코딩: x [N, C](squash된 값) → [N, C × 17]. 구간마다 (x − 하한) / 폭을 0–1로 자른다."""
        return ((x.float()[..., None] - self.ple_lo) / self.ple_w).clamp(0, 1).flatten(1)

    def _typed_stem(self, b: dict, kind: torch.Tensor) -> torch.Tensor:
        """V4-B 유형별 수치 스템 [S, d]: 토큰 유형(종류 0–15, 전투 계수는 16 + 하위 유형 0–4)별 블록 선형 → SiLU → 선형,
        더하기 핵심 토큰(플레이어·적·카드·전역·전투 계수)의 핵심 열 PLE를 유형 블록으로 나눈 선형. 블록은 원-핫 외적으로 만든다(feat_v29와 같은 패턴,
        불리언 인덱싱·주기 동기화 없음). 전투 계수 하위 유형은 squash된 특징 0을 되돌려(expm1) 반올림한다."""
        tf = b["tok_feats"]
        x = tf[:, :STEM_F] if tf.shape[1] >= STEM_F else F.pad(tf, (0, STEM_F - tf.shape[1]))
        sub = torch.round(torch.expm1(x[:, 0].float().clamp(0, 2))).long().clamp(0, 4)
        cstat = kind == COMBAT_STAT
        t = torch.where(cstat, 16 + sub, kind.clamp(0, 15))
        oh = F.one_hot(t, STEM_TYPES).to(x.dtype)
        h = self.ts_out(F.silu(self.ts_in((oh[:, :, None] * x[:, None, :]).reshape(x.shape[0], -1))))
        # PLE 그룹: 0 플레이어 생물, 1 적 생물, 2 카드·선택된 카드, 3 전역, 4 전투 계수, 그 밖은 0(기여 없음)
        cre = kind == CREATURE
        player = x[:, 5] > 0.3        # 생물 특징 5 = 플레이어 여부(squash(1) ≈ 0.69)
        grp = torch.where(cre & player, 0, torch.where(cre, 1, torch.where((kind == CARD) | (kind == SELECTED_CARD), 2,
                          torch.where(kind == GLOBAL, 3, torch.where(cstat, 4, -1)))))
        go = F.one_hot(grp.clamp(min=0), len(PLE_TOK_COLS)).to(x.dtype) * (grp >= 0).to(x.dtype)[:, None]       # [S, 5]
        cols = self.ple_tok_cols[grp.clamp(min=0)]                       # [S, 8] 행마다 자기 그룹의 열
        p = self._ple(torch.gather(x, 1, cols)).to(x.dtype)              # [S, 8 × 17]
        return (h + self.ts_ple((go[:, :, None] * p[:, None, :]).reshape(x.shape[0], -1))).to(x.dtype)

    def _cand_stem(self, b: dict) -> torch.Tensor:
        """V4-B 후보 핵심 열 PLE [C, d]: 전투 후보와 비전투 후보 두 블록(행이 비전투 결정인지로 나눔)."""
        cf = b["cand_feats"]
        n = max(max(c) for c in PLE_CAND_COLS) + 1
        x = cf if cf.shape[1] >= n else F.pad(cf, (0, n - cf.shape[1]))
        mac = b["macro"][b["cand_step"]].long()
        p = self._ple(torch.gather(x, 1, self.ple_cand_cols[mac])).to(x.dtype)
        go = F.one_hot(mac, 2).to(x.dtype)
        return self.ts_cple((go[:, :, None] * p[:, None, :]).reshape(x.shape[0], 2 * p.shape[1]))

    def _xmem_kv(self, b: dict, e: torch.Tensor):
        """V4-A 단계 메모리 → (K, V, 키 편향). 메모리 토큰 = 기록 임베딩(소유자에 더하기 전의 e) + 역할·소유자·하위 코드 임베딩, LayerNorm.
        단계마다 [null, 메모리 토큰 0..n−1, 패딩]으로 [B, 1 + W, d]에 깔고(features.collate_ragged의 mem_flat), K·V를 한 번에 투영한다.
        null 키는 항상 유효라 메모리가 빈 단계도 소프트맥스가 정의된다(NaN 없음). 호스트 동기화 없음(W는 mem_width_ref 모양 또는 정수)."""
        if b.get("mem_tok") is None:
            raise RuntimeError("xmem_attn 망에는 메모리 토큰이 있는 배치가 필요합니다(features.collate_ragged(xmem=True) 또는 features.XMEM)")
        B, d = b["core_idx"].shape[0], e.shape[1]
        W = b["mem_width_ref"].shape[0] if "mem_width_ref" in b else b["mem_W"]
        m = (self._take(e, b["mem_tok"]) + self.xm_role(b["mem_role"]).to(e.dtype) + self.xm_owner(b["mem_owner"]).to(e.dtype)
             + self.xm_sub(b["mem_sub"]).to(e.dtype))
        m = self.xm_norm(m).to(e.dtype)
        flat = b["mem_flat"]
        body = e.new_zeros(B * W, d).index_copy(0, flat, m).view(B, W, d)
        keys = torch.cat([self.xm_null.to(e.dtype).expand(B, 1, d), body], 1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=e.device),
                           torch.zeros(B * W, dtype=torch.bool, device=e.device).index_fill(0, flat, True).view(B, W)], 1)
        H = self.cfg.heads
        kv = self.xm_kv(keys).view(B, 1 + W, 2, H, d // H)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)        # [B, H, 1 + W, dh]
        bias = torch.zeros(valid.shape, dtype=e.dtype, device=e.device).masked_fill(~valid, float("-inf"))[:, None, None, :]
        return k, v, bias

    def _xmem_kv_packed(self, b: dict, e: torch.Tensor):
        """T1-1 패킹 단계 메모리 → 중첩 텐서 (k_nt, v_nt). 단계마다 [null, 메모리 토큰 0..n-1]만 연속 배치해 패딩·마스크를 없앤다."""
        if b.get("mem_tok") is None:
            raise RuntimeError("xmem_attn 망에는 메모리 토큰이 있는 배치가 필요합니다(features.collate_ragged(xmem=True) 또는 features.XMEM)")
        B, d, H = b["core_idx"].shape[0], e.shape[1], self.cfg.heads
        off = b["mem_off"]
        m = (self._take(e, b["mem_tok"]) + self.xm_role(b["mem_role"]).to(e.dtype) + self.xm_owner(b["mem_owner"]).to(e.dtype)
             + self.xm_sub(b["mem_sub"]).to(e.dtype))
        m = self.xm_norm(m).to(e.dtype)
        keys = (e.new_zeros(m.shape[0] + B, d).index_copy(0, b["mem_dest"], m)
                .index_copy(0, off[:-1], self.xm_null.to(e.dtype).expand(B, d)))
        w, bias = self.xm_kv.weight, self.xm_kv.bias
        k = F.linear(keys, w[:d], bias[:d]).to(e.dtype).view(-1, H, d // H)
        v = F.linear(keys, w[d:], bias[d:]).to(e.dtype).view(-1, H, d // H)
        wmax = 1 + (b["mem_width_ref"].shape[0] if "mem_width_ref" in b else b["mem_W"])
        k_nt = torch.nested.nested_tensor_from_jagged(k, off, min_seqlen=1, max_seqlen=wmax).transpose(1, 2)
        v_nt = torch.nested.nested_tensor_from_jagged(v, off, min_seqlen=1, max_seqlen=wmax).transpose(1, 2)
        return k_nt, v_nt

    def _run_encoder(self, x: torch.Tensor, pad: torch.Tensor, xm, idx=None, mask=None) -> torch.Tensor:
        """패딩 경로(그룹·단일)의 트렁크. 메모리와 어댑터가 모두 없으면 self.encoder 한 번 호출.
        있으면 층을 하나씩 돌며 xmem_layers 층 뒤에서 메모리를 읽는다(idx: 이 그룹의 단계 번호, None이면 전체 B 순서)."""
        if xm is None and mask is None:
            return self.encoder(x, src_key_padding_mask=pad)
        if xm is not None:
            k, v, bias = xm
            if idx is not None:
                k, v, bias = k[idx], v[idx], bias[idx]
        if mask is not None and idx is not None:
            mask = mask[idx]
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x, src_key_padding_mask=pad)
            if mask is not None:
                x = self.cx(x, i, mask)
            j = self._xm_slot.get(i) if xm is not None else None
            if j is not None:
                x = x + self.xm_read[j](x, k, v, bias).to(x.dtype)
        return x

    def _encode(self, b: dict, rec: dict | None = None, act: torch.Tensor | None = None):
        """rec：回灌第二遍要加的量（_recycle 的结果；None 为普通的一遍）。
        act：架构 1（unified_cand）时候选的动作嵌入 [C, d]（_cand_act 的结果，含回灌的加量）；不给时这里按 rec 自己算。
        返回 (e, ctx, g)；unified_cand 时多一项 c_ctx [C, d]（候选在编码器里的上下文表示），g 仍是第 2 项（deck_score 读 [2]）。"""
        ti = b["tok_ints"]
        kind, ids, zone, _owner, aux = ti.unbind(-1)
        vs = self.cfg.vocab_size
        # 版本 27 的记录特征 20、21 先整段拆出（不论 obs_v27），后面的映射只看 0–19；没打开时这两列不进任何映射
        tf, tf27 = b["tok_feats"][:, :20], b["tok_feats"][:, 20:22]
        tf, tf15 = _split_v15(tf, kind)
        if self.cfg.obs_v16:
            tf, tf16 = _split_v16(tf, kind)
        if self.cfg.obs_v17:
            tf, tf17 = _split_v17(tf, kind)
        if self.cfg.obs_v18:
            tf, tf18 = _split_v18(tf, kind)
        tf, tf19 = _split_v19(tf, kind)     # 不论 obs_v19 都拆出来：没打开时这几列不进任何映射（旧模型读版本 19 的帧输出不变）
        tf, tf14 = _split_v14(tf, kind)
        tf, tf13 = _split_v13(tf, kind)
        tf, tf_new = _split_v11(tf, kind)
        content = b["actor_content"] if "actor_content" in b else self._content()
        # 按 ID 取行用 F.embedding：反向时按 ID 排序累加，不像下标取值那样在打击、防御这类高频 ID 上抢原子加（显卡上学习曾因此慢了六成）
        e = (self._vemb("id_emb", ids.clamp(0, vs - 1)) + self._vemb("aux_emb", aux.clamp(0, vs - 1)) + self.kind_emb(kind.clamp(0, self.cfg.n_kinds - 1))
             + self.zone_emb(zone.clamp(0, self.cfg.n_zones - 1)) + self.feat(tf[:, :16]) + self._feat_tail(tf, kind)
             + (F.embedding(ids.clamp(0, vs - 1), content) + F.embedding(aux.clamp(0, vs - 1), content)).to(tf.dtype))     # [S, d]
        # 版本 11 的新特征走单独的清零映射；战斗计数记录（类型 15）只用它和类型嵌入（升级时那一行清零），上线时输出与版本 10 相同
        v11 = self.feat_v11(tf_new).to(e.dtype)
        e = torch.where((kind == COMBAT_STAT)[:, None], v11 + self.kind_emb(kind.clamp(0, self.cfg.n_kinds - 1)).to(e.dtype), e + v11)
        if self.cfg.macro_attend:       # 类型 16 以上原来按 15（战斗计数）取了类型嵌入，换成自己的
            ext = kind >= self.cfg.n_kinds
            e = torch.where(ext[:, None], e - self.kind_emb(kind.clamp(0, self.cfg.n_kinds - 1)).to(e.dtype)
                            + self.kind_x((kind - self.cfg.n_kinds).clamp(0, 3)).to(e.dtype), e)
        e = e + self.feat_v13(tf13).to(e.dtype) + self.feat_v14(tf14).to(e.dtype) + self.feat_v15(tf15).to(e.dtype)
        if self.cfg.obs_v16:
            e = e + self.feat_v16(tf16[:, 12:15]).to(e.dtype)
            if b.get("gain_tok") is not None and b["gain_tok"].numel():
                e = e.index_add(0, b["gain_tok"], (self._vemb("aux_emb", b["gain_id"].clamp(0, vs - 1)) * self.gain_gate).to(e.dtype))
        if self.cfg.obs_v17:
            e = e + self.pw_order(tf17[:, 7:8]).to(e.dtype)
        if self.cfg.obs_v18:
            e = e + self.map_v18(tf18[:, 16:19]).to(e.dtype)
        if self.cfg.obs_v19:
            e = e + self.feat_v19(torch.cat([tf19[:, 8:12], tf19[:, 16:20]], -1)).to(e.dtype)
        if self.cfg.obs_v27 and tf27.shape[1] == 2:
            e = e + self.feat_v27(tf27).to(e.dtype)
        if self.cfg.obs_v29 and b["tok_feats"].shape[1] >= 22 + V29_TF:     # 格式 29：记录新列 22–29 按记录类型放进各自的一块
            tf29 = b["tok_feats"][:, 22:22 + V29_TF]
            kb = F.one_hot(kind.clamp(0, V29_KINDS - 1), V29_KINDS).to(tf29.dtype) * (kind < V29_KINDS).to(tf29.dtype)[:, None]
            e = e + self.feat_v29((kb[:, :, None] * tf29[:, None, :]).reshape(tf29.shape[0], -1)).to(e.dtype)
        if self.cfg.typed_stem:     # V4-B 유형별 수치 스템 + 토큰 PLE(전투 계수도 포함: 위의 where 뒤에 더한다)
            e = e + self._typed_stem(b, kind).to(e.dtype)
        gb = b["glob_boss"].clamp(0, vs - 1)
        gl = b["glob_last"].clamp(0, vs - 1)
        e = e.index_add(0, b["glob_tok"], (self._vemb("boss_emb", gb).sum(1) + self._vemb("boss2_emb", gb[:, 1]) + self.hist_lin(b["glob_hist"])
                                         + self._vemb("hist_n_emb", gl[:, 0]) + self._vemb("hist_e_emb", gl[:, 1]) + self.stage_lin(b["glob_stage"])
                                         + (self.draw_lin(b["glob_draw"]) if self.cfg.obs_v16 else 0)
                                         + (self.shop_lin(b["glob_shop"]) if self.cfg.obs_v17 else 0)
                                         + (self.v18_lin(b["glob_v18"]) if self.cfg.obs_v18 else 0)
                                         + (self.v19_lin(b["glob_v19"]) if self.cfg.obs_v19 and b.get("glob_v19") is not None else 0)).to(e.dtype))
        if self.cfg.domain_calc:    # Proposal 3: 전역 기록에 glob_dc 사영(0 초기화)
            e = e.index_add(0, b["glob_tok"], self.dc.glob_add(b, e.dtype))
        if self.cfg.tactical_calc:  # Rust 전술 계산기: 전역 기록에 glob_tc 사영(0 초기화, dc 바로 뒤)
            e = e.index_add(0, b["glob_tok"], self.tc.glob_add(b, e.dtype))
        if b.get("enc_src") is not None and b["enc_src"].numel():
            es = b["enc_src"]; eid = ids[es].clamp(0, vs - 1); ef = b["tok_feats"][es]
            e = e.index_add(0, b["enc_dst"], (self._vemb("enc_next", eid) * ef[:, 5:6] + self._vemb("enc_bag", eid) * ef[:, 4:5] + self._vemb("enc_seen", eid) * ef[:, 3:4]).to(e.dtype))
        d = e.shape[1]
        B, K = b["core_idx"].shape

        # V4-A 메모리: 소유자에 더하기 전의 기록 임베딩으로 만든다(파워·예고도 자기 자신의 표현으로 메모리에 들어간다)
        use_jagged_xm = self.fast and e.is_cuda and b.get("mem_off") is not None
        xm = (self._xmem_kv_packed(b, e) if use_jagged_xm else self._xmem_kv(b, e)) if self.cfg.xmem_attn else None
        xkw = {} if xm is None else {"xm": xm}      # 꺼져 있으면 주의 함수 호출 형태가 v4 이전과 같다(테스트·도구의 바꿔치기 호환)
        # 能力加到所属生物；招式预告加到所属怪物（两者都按加之前的记录嵌入算）
        mv = self.move_out(F.gelu(self.move_in(self._take(e, b["mv_src"])))).to(e.dtype)   # 学习进程 bf16 混合精度下 MLP 输出为 bf16，index_add 要求同类型
        pw = self._take(e, b["pw_src"])
        pw = pw + self.bind_pw_out(F.gelu(self.bind_pw_in(pw))).to(e.dtype)
        if self.cfg.obs_v17:
            ps = b["pw_src"]
            ret = (kind[ps] == POWER) & (b["tok_feats"][ps, 19] > 0)
            pw = torch.where(ret[:, None], pw * self.ret_gate.to(pw.dtype), pw)
        if self.cfg.obs_v18:
            ps = b["pw_src"]
            bridge = (kind[ps] == POWER) & (b["tok_feats"][ps, 18] > 0)
            pw = torch.where(bridge[:, None], pw * self.bridge_gate.to(pw.dtype), pw)
        # 版本 19：商店里买不起的商品记录（能力类、特征 17 为 1）：打开 obs_v19 时乘清零的门控，没打开时不计入
        ps = b["pw_src"]
        locked = (kind[ps] == POWER) & (b["tok_feats"][ps, 17] > 0)
        pw = torch.where(locked[:, None], pw * self.shop_gate.to(pw.dtype) if self.cfg.obs_v19 else torch.zeros_like(pw), pw)
        e = e.index_add(0, b["pw_dst"], pw).index_add(0, b["mv_dst"], mv)
        if rec is not None:     # 回灌：被候选引用的记录加上第一遍对这些候选的看法
            e = e.index_add(0, rec["tok"], rec["tok_add"].to(e.dtype))

        # 汇总槽：每条记录先过小网络，再平均
        pt = self._take(e, b["pool_tok"])
        pt = pt + self.bind_pool_out(F.gelu(self.bind_pool_in(pt))).to(e.dtype)
        sums = e.new_zeros(B * N_POOLS, d).index_add_(0, b["pool_dst"], pt).view(B, N_POOLS, d)
        pools = (sums / b["pool_cnt"][..., None].clamp(min=1) + self.pool_emb
                 + (torch.log1p(b["pool_cnt"])[..., None] * self.pool_n).to(sums.dtype))
        if rec is not None:     # 回灌：这一步第一遍的分布统计加到各汇总槽（进注意力）
            pools = pools + rec["pool"][:, None, :].to(pools.dtype)
        if self.cfg.unified_cand:       # 架构 1：候选作为记录进主干编码器
            if act is None:
                act = self._cand_act(b, rec["cand"] if rec is not None else None)
            u_cand = self._uc_tokens(b, e, act)
            if self.fast and e.is_cuda:
                return self._attend_packed(b, e, pools, u_cand, **xkw)
            return self._attend_grouped_uc(b, e, pools, u_cand, **xkw)
        if self.fast and e.is_cuda:
            return self._attend_packed(b, e, pools, **xkw)

        # 注意力：核心记录 + 汇总槽；按核心数分组，各组只填充到组内最长。
        # 上下文表示按记录存成 [S, d]（非核心记录的行为 0，不会被引用），不按整批最长的核心数填充成 [B, K, d]：
        # 地图决策有八十多个核心记录，只占样本的 3%，却会把整批的填充张量撑大好几倍（实测学习慢一倍多）
        no_pad = torch.zeros(B, N_POOLS, dtype=torch.bool, device=e.device)
        g = e.new_zeros(B, d); pos, val = [], []
        mask = self.cx.routing(b, self.char_lut) if self.cfg.char_adapter else None
        for idx, kg in b["groups"]:
            ci, cm = b["core_idx"][idx, :kg], b["core_mask"][idx, :kg]
            x = torch.cat([e[ci], pools[idx]], 1)
            pad = torch.cat([~cm, no_pad[idx]], 1)
            h = self.norm(self._run_encoder(x, pad, xm, idx, mask))
            valid = (~pad).to(h.dtype)[..., None]
            pos.append(ci[cm]); val.append(h[:, :kg][cm])
            # .to(g.dtype)：fp32 下是空操作；推理用 bf16 / fp16 自动混合精度时 h 是半精度、g 是 fp32，index_put 要求同类型
            g = g.index_put((idx,), ((h * valid).sum(1) / valid.sum(1).clamp(min=1)).to(g.dtype))
        val = torch.cat(val)
        ctx = val.new_zeros(e.shape[0], d).index_put((torch.cat(pos),), val)
        g = g + self.dec_emb(b["decision"].clamp(0, self.cfg.n_decisions - 1)) + self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1))
        return e, ctx, g

    def _attend_packed(self, b: dict, e: torch.Tensor, pools: torch.Tensor, u_cand: torch.Tensor | None = None, xm=None):
        """打包变长的注意力（fast）：样本 i 的序列 = 它的核心记录（按 core_idx 顺序）+ N_POOLS 个汇总槽，各样本首尾相接成 [总长, d]；
        归一化、投影、前馈逐记录一次算完，注意力用嵌套张量（jagged）的 scaled_dot_product_attention，每个样本只看自己的记录。
        与 _encode 里按核心数分组、组内填充的做法等价（含编码后归一化、全局表示取所有有效记录的平均）。
        架构 1（unified_cand，u_cand 为候选记录 [C, d]）：序列末尾再接本步的候选（upk_*，unified_packed_meta），g 对核心记录、汇总槽、候选一起平均，
        另返回候选的上下文表示 c_ctx [C, d]（没有候选时为 [0, d]）。"""
        d = e.shape[1]
        B = b["core_idx"].shape[0]
        uc = self.cfg.unified_cand
        dest_cand = None
        if uc:
            if "upk_offsets" in b:      # 组批线程预先算好（unified_packed_meta）
                offsets, L, core_tok, dest_core, dest_pool, dest_cand, seg = (b[k] for k in ("upk_offsets", "upk_len", "upk_core_tok", "upk_dest_core", "upk_dest_pool",
                                                                                            "upk_dest_cand", "upk_seg"))
                T = seg.shape[0]
                max_len = b["upk_max_ref"].shape[0] if "upk_max_ref" in b else b["upk_max"]
            else:
                cm = b["core_mask"]
                cs = b["cand_step"]
                n = cm.sum(1)
                m = torch.bincount(cs, minlength=B)[:B]
                L = n + N_POOLS + m
                offsets = torch.zeros(B + 1, dtype=torch.long, device=e.device)
                offsets[1:] = torch.cumsum(L, 0)
                rows, cols = cm.nonzero(as_tuple=True)
                core_tok = b["core_idx"][rows, cols]
                dest_core = offsets[rows] + cols
                dest_pool = ((offsets[:-1] + n)[:, None] + torch.arange(N_POOLS, device=e.device)).reshape(-1)
                coff = torch.zeros(B + 1, dtype=torch.long, device=e.device)
                coff[1:] = torch.cumsum(m, 0)
                order = torch.argsort(cs, stable=True)
                rank = torch.empty_like(cs).index_copy_(0, order, torch.arange(cs.shape[0], device=e.device) - coff[cs[order]])
                dest_cand = offsets[cs] + n[cs] + N_POOLS + rank
                T = int(offsets[-1]); max_len = None
                seg = torch.repeat_interleave(torch.arange(B, device=e.device), L, output_size=T)
        elif "pk_offsets" in b:       # 组批线程在 CPU 上预先算好（packed_meta），前向里不再有 nonzero、取总长这类主机同步
            offsets, L, core_tok, dest_core, dest_pool, seg = (b[k] for k in ("pk_offsets", "pk_len", "pk_core_tok", "pk_dest_core", "pk_dest_pool", "pk_seg"))
            T = seg.shape[0]
            max_len = b["pk_max_ref"].shape[0] if "pk_max_ref" in b else b["pk_max"]
        else:
            cm = b["core_mask"]
            n = cm.sum(1)
            L = n + N_POOLS
            offsets = torch.zeros(B + 1, dtype=torch.long, device=e.device)
            offsets[1:] = torch.cumsum(L, 0)
            rows, cols = cm.nonzero(as_tuple=True)
            core_tok = b["core_idx"][rows, cols]
            dest_core = offsets[rows] + cols
            dest_pool = ((offsets[:-1] + n)[:, None] + torch.arange(N_POOLS, device=e.device)).reshape(-1)
            T = int(offsets[-1]); max_len = None
            seg = torch.repeat_interleave(torch.arange(B, device=e.device), L, output_size=T)
        x = (e.new_zeros(T, d).index_copy(0, dest_core, torch.index_select(e, 0, core_tok))
             .index_copy(0, dest_pool, pools.reshape(-1, d).to(e.dtype)))
        if uc:      # 候选记录放在各步序列的末尾（没有候选时 dest_cand 为空，什么也不写）
            x = x.index_copy(0, dest_cand, u_cand.to(e.dtype))
        H = self.cfg.heads
        dh = d // H
        xm_jagged = xm is not None and len(xm) == 2
        if xm is not None and not xm_jagged:      # 조밀 폴백(mem_off 없는 구 배치)
            Lq = max_len if max_len is not None else int(L.max())
            xm_flat = seg * Lq + (torch.arange(T, device=e.device) - offsets[seg])
        mask = self.cx.routing(b, self.char_lut, seg) if self.cfg.char_adapter else None
        for li, layer in enumerate(self.encoder.layers):       # 与 nn.TransformerEncoderLayer(norm_first=True, 激活 relu, 无 dropout) 相同的计算
            h = layer.norm1(x)
            qkv = F.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).view(T, 3, H, dh)
            q, k, v = (torch.nested.nested_tensor_from_jagged(qkv[:, j], offsets, min_seqlen=N_POOLS if max_len is not None else None, max_seqlen=max_len).transpose(1, 2)
                       for j in range(3))
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).values().reshape(T, d)
            x = x + layer.self_attn.out_proj(o)
            x = x + layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
            if mask is not None:
                x = self.cx(x, li, mask)
            j = self._xm_slot.get(li) if xm is not None else None
            if j is not None:
                if xm_jagged:
                    x = x + self.xm_read[j].forward_packed(x, offsets, xm[0], xm[1], N_POOLS if max_len is not None else None, max_len).to(x.dtype)
                else:
                    xq = x.new_zeros(B * Lq, d).index_copy(0, xm_flat, x).view(B, Lq, d)
                    x = x + torch.index_select(self.xm_read[j](xq, *xm).reshape(B * Lq, d), 0, xm_flat).to(x.dtype)
        x = self.norm(x)
        g = x.new_zeros(B, d).index_add_(0, seg, x) / L[:, None].to(x.dtype)
        ctx = x.new_zeros(e.shape[0], d).index_copy(0, core_tok, torch.index_select(x, 0, dest_core))
        g = g + self.dec_emb(b["decision"].clamp(0, self.cfg.n_decisions - 1)) + self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1))
        if uc:
            return e, ctx, g, torch.index_select(x, 0, dest_cand)
        return e, ctx, g

    def _cand_act(self, b: dict, cand_add: torch.Tensor | None = None) -> torch.Tensor:
        """候选的动作嵌入 [C, d]（动作类型、候选词表 ID、候选数值的各映射，回灌第二遍的加量 cand_add，格式 29 的新列），与 forward_all 里写在一起的那段逐位相同。"""
        vs = self.cfg.vocab_size
        ci = b["cand_ints"]
        act = self.act_emb(ci[:, 0].clamp(0, self.cfg.n_actions - 1)) + self._vemb("cand_id_emb", ci[:, 3].clamp(0, vs - 1)) + self.cand_feat(b["cand_feats"][:, :4]) + self._cand_tail(b["cand_feats"][:, 4:8], ci[:, 0])
        if self.cfg.obs_v19 and b["cand_feats"].shape[1] >= 12:
            act = act + self.cand_v19(b["cand_feats"][:, 8:12])
        if self.cfg.obs_v26 and b["cand_feats"].shape[1] >= 14:
            act = act + self.cand_v26(b["cand_feats"][:, 12:14])
        if cand_add is not None:
            act = act + cand_add.to(act.dtype)
        act = act + self._cand_v29(b, act)
        if self.cfg.domain_calc:    # Proposal 3: 후보에 cand_dc 사영(0 초기화)
            act = act + self.dc.cand_add(b, act)
        if self.cfg.tactical_calc:  # Rust 전술 계산기: 후보에 cand_tc 사영(0 초기화, dc 바로 뒤)
            act = act + self.tc.cand_add(b, act)
        if self.cfg.typed_stem:     # V4-B 후보 핵심 열 PLE
            act = act + self._cand_stem(b).to(act.dtype)
        return act

    def _uc_tokens(self, b: dict, e: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """架构 1 的候选记录 [C, d]（编码之前）：uc_in([A, B, 动作嵌入]) + uc_type_emb（+ ln(cand_mult) × uc_mult_emb）。
        A、B 取被引用记录编码之前的嵌入 e[idx mod S]（cand_a / cand_b 指向“上下文表示 [S] + 记录嵌入 [S]”的拼接表，取模即记录本身），没有引用为 none_ref。
        不用布尔下标（没有主机同步）；C = 0 时各项都是 [0, d]。"""
        S = e.shape[0]

        def ref(idx):
            return torch.where((idx >= 0)[:, None], self._take(e, idx.clamp(min=0) % S), self.none_ref.to(e.dtype))
        u = self.uc_in(torch.cat([ref(b["cand_a"]), ref(b["cand_b"]), act.to(e.dtype)], -1))
        u = u + self.uc_type_emb.to(u.dtype)
        mult = b.get("cand_mult")
        if mult is not None:
            u = u + torch.log(mult).to(u.dtype)[:, None] * self.uc_mult_emb.to(u.dtype)
        return u

    def _attend_grouped_uc(self, b: dict, e: torch.Tensor, pools: torch.Tensor, u_cand: torch.Tensor, xm=None):
        """架构 1 不打包时（采集、评测、CPU）的注意力：按 b["groups"] 分组，每组的序列 = 核心记录（填充到组内最长）+ N_POOLS 个汇总槽
        + 本组各步的候选（填充到组内最多的候选数 M_g），过主干编码器（src_key_padding_mask 遮住填充）。与 _attend_packed 的 unified_cand 路径数学等价。
        返回 (e, ctx, g, c_ctx)。M_g = 0（局面视图、已结束的对局）时候选那一段为空。
        只有一组、含全部 B 步时（B < MIN_GROUPED 的采集 / 评测批总是如此）走 _attend_single_uc，其余走 _attend_multi_uc。"""
        xkw = {} if xm is None else {"xm": xm}
        B = b["core_idx"].shape[0]
        if "dense_width_ref" in b and "identity_group_idx" in b:
            return self._attend_single_uc(b, e, pools, u_cand, b["core_idx"].shape[1], **xkw)
        groups = b["groups"]
        if len(groups) == 1 and groups[0][0].shape[0] == B:
            idx, kg = groups[0]
            if idx is b.get("identity_group_idx") or (
                idx.device.type == "cpu" and torch.equal(idx, torch.arange(B, device=idx.device))
            ):
                return self._attend_single_uc(b, e, pools, u_cand, kg, **xkw)
        return self._attend_multi_uc(b, e, pools, u_cand, **xkw)

    def _attend_multi_uc(self, b: dict, e: torch.Tensor, pools: torch.Tensor, u_cand: torch.Tensor, xm=None):
        """_attend_grouped_uc 的一般路径（任意多组）。"""
        d = e.shape[1]
        B = b["core_idx"].shape[0]
        cs = b["cand_step"]
        C = cs.shape[0]
        nc = torch.bincount(cs, minlength=B)[:B]
        coff = torch.zeros(B + 1, dtype=torch.long, device=e.device)
        coff[1:] = torch.cumsum(nc, 0)
        order = torch.argsort(cs, stable=True)
        rank = torch.empty_like(cs).index_copy_(0, order, torch.arange(C, device=e.device) - coff[cs[order]])
        no_pad = torch.zeros(B, N_POOLS, dtype=torch.bool, device=e.device)
        g = e.new_zeros(B, d); pos, val = [], []
        c_ctx = None
        mask = self.cx.routing(b, self.char_lut) if self.cfg.char_adapter else None
        for idx, kg in b["groups"]:
            ci, cm = b["core_idx"][idx, :kg], b["core_mask"][idx, :kg]
            Bg = idx.shape[0]
            Mg = int(nc[idx].max()) if Bg else 0
            gpos = torch.full((B,), -1, dtype=torch.long, device=e.device).index_copy(0, idx, torch.arange(Bg, device=e.device))
            sel = (gpos[cs] >= 0).nonzero().squeeze(-1)
            flat = gpos[cs[sel]] * Mg + rank[sel]
            cand_pad = u_cand.new_zeros(Bg * Mg, d).index_copy(0, flat, u_cand[sel]).view(Bg, Mg, d).to(e.dtype)
            cand_mask = torch.zeros(Bg * Mg, dtype=torch.bool, device=e.device).index_fill(0, flat, True).view(Bg, Mg)
            x = torch.cat([e[ci], pools[idx].to(e.dtype), cand_pad], 1)
            pad = torch.cat([~cm, no_pad[idx], ~cand_mask], 1)
            h = self.norm(self._run_encoder(x, pad, xm, idx, mask))
            valid = (~pad).to(h.dtype)[..., None]
            pos.append(ci[cm]); val.append(h[:, :kg][cm])
            g = g.index_put((idx,), ((h * valid).sum(1) / valid.sum(1).clamp(min=1)).to(g.dtype))
            cv = h[:, ci.shape[1] + N_POOLS:].reshape(Bg * Mg, d)[flat]
            c_ctx = (cv.new_zeros(C, d) if c_ctx is None else c_ctx).index_put((sel,), cv.to(c_ctx.dtype if c_ctx is not None else cv.dtype))
        val = torch.cat(val)
        ctx = val.new_zeros(e.shape[0], d).index_put((torch.cat(pos),), val)
        if c_ctx is None:
            c_ctx = val.new_zeros(C, d)
        g = g + self.dec_emb(b["decision"].clamp(0, self.cfg.n_decisions - 1)) + self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1))
        return e, ctx, g, c_ctx

    def _attend_single_uc(self, b: dict, e: torch.Tensor, pools: torch.Tensor, u_cand: torch.Tensor, kg: int, xm=None):
        """_attend_grouped_uc 只有一组、组里正好是全部 B 步时的快路径（采集 / 评测的小批：features._groups 在 B < MIN_GROUPED 时只给一组）。
        各步互不相同，长 B 的一组就是全部步：按步号的自然顺序排行（与组内顺序无关，编码器逐行独立），于是不需要 gpos / sel 这层映射——
        全部候选都在这一组里，行号就是 cand_step。比一般路径少：bincount（显卡上要读最大值）、nonzero、两处布尔压缩（ci[cm]、h[cm]）
        与 g / c_ctx 的按下标写回；只剩一次读 M = max n_cand（决定填充宽度）。ctx 用 index_add 写回（有效核心记录的下标互不相同，
        无效位置按 0 加到第 0 行，值不变），与一般路径逐位相同。C = 0（局面视图、已结束的对局）时不读 M，候选段为空。"""
        d = e.shape[1]
        B = b["core_idx"].shape[0]
        S = e.shape[0]
        dev = e.device
        cs = b["cand_step"]
        C = cs.shape[0]
        ci, cm = b["core_idx"][:, :kg], b["core_mask"][:, :kg]
        k = ci.shape[1]
        flat = None
        if C and "dense_width_ref" in b:
            Mg = b["dense_width_ref"].shape[0]
            flat = b["ca_dense_flat"]
        elif C:
            nc = torch.zeros(B, dtype=torch.long, device=dev).index_add_(0, cs, torch.ones_like(cs))
            coff = torch.zeros(B + 1, dtype=torch.long, device=dev)
            coff[1:] = torch.cumsum(nc, 0)
            order = torch.argsort(cs, stable=True)
            rank = torch.empty_like(cs).index_copy_(0, order, torch.arange(C, device=dev) - coff[cs[order]])
            Mg = int(nc.max())
            flat = cs * Mg + rank
        if C:
            cand_pad = u_cand.new_zeros(B * Mg, d).index_copy(0, flat, u_cand).view(B, Mg, d).to(e.dtype)
            cand_mask = torch.zeros(B * Mg, dtype=torch.bool, device=dev).index_fill(0, flat, True).view(B, Mg)
        else:
            Mg = 0
            cand_pad = e.new_zeros(B, 0, d)
            cand_mask = torch.zeros(B, 0, dtype=torch.bool, device=dev)
        x = torch.cat([e[ci], pools.to(e.dtype), cand_pad], 1)
        pad = torch.cat([~cm, torch.zeros(B, N_POOLS, dtype=torch.bool, device=dev), ~cand_mask], 1)
        mask = self.cx.routing(b, self.char_lut) if self.cfg.char_adapter else None
        h = self.norm(self._run_encoder(x, pad, xm, mask=mask))
        valid = (~pad).to(h.dtype)[..., None]
        g = ((h * valid).sum(1) / valid.sum(1).clamp(min=1)).to(e.dtype)
        hc = h[:, :k]
        ctx = hc.new_zeros(S, d).index_add(0, ci.reshape(-1), torch.where(cm[..., None], hc, torch.zeros((), dtype=hc.dtype, device=dev)).reshape(-1, d))
        if C:
            c_ctx = h[:, k + N_POOLS:].reshape(B * Mg, d)[flat]
        else:
            c_ctx = h.new_zeros(0, d)
        g = g + self.dec_emb(b["decision"].clamp(0, self.cfg.n_decisions - 1)) + self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1))
        return e, ctx, g, c_ctx

    def _cand_tail(self, x: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """候选特征 4–7：占卜的候选走 cand_feat_v15（版本 15），购买候选走 cand_feat_v16（版本 16，obs_v16 时），其余走 cand_feat_x（版本 9，出牌的伤害预览）。"""
        mg = (act == MINIGAME_CELL)[:, None].to(x.dtype)
        if not self.cfg.obs_v16:
            return self.cand_feat_x(x * (1 - mg)) + self.cand_feat_v15(x * mg)
        buy = (act == BUY)[:, None].to(x.dtype)
        return self.cand_feat_x(x * (1 - mg - buy)) + self.cand_feat_v15(x * mg) + self.cand_feat_v16(x * buy)

    def _feat_tail(self, tf: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        """记录特征 16–19：生物记录走 feat_c（版本 10），其余走 feat_x（版本 9）。"""
        x = tf[:, 16:20]
        cr = (kind == 2)[:, None].to(x.dtype)       # TokenKind.CREATURE
        return self.feat_x(x * (1 - cr)) + self.feat_c(x * cr)

    def _content(self) -> torch.Tensor:
        """内容先验映射后的整张表 [词表, d]：先映射整张表再按 ID 取，比逐记录映射省。不求梯度时（采集、评测的推理）按权重缓存，
        权重没变就不重算（load_state 原地拷贝会让 _version 变化）。"""
        w = self.content_proj.weight
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            return self.content_proj(self.content_table.to(w.dtype))
        key = (w.data_ptr(), w._version, w.dtype, w.device)
        if getattr(self, "_content_key", None) != key:
            self._content_cache = self.content_proj(self.content_table.to(w.dtype))
            self._content_key = key
        return self._content_cache

    def deck_score(self, b: dict) -> torch.Tensor:
        """牌组打分的对数几率（sigmoid 后为 0–1 的 Boss 成绩预测）；b 应由 deck_view 的局面组成。"""
        return self.phi_mlp(self._encode(b)[2]).squeeze(-1)

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """b 为 Batch.to() 的结果；记录和候选是整批拼接的一维序列，见 features.py。"""
        self._check_dedup(b)
        if self.cfg.public_value_head:
            return self.forward_infer(b)
        return self.forward_phi(b)[:2]

    def forward_phi(self, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """同时给出每行的牌组打分对数几率：采集进程把局面视图和决策拼成一批，只跑一遍编码器。"""
        return self.forward_all(b, private_value=True, skip_aux=True)[:3]

    def forward_actor(self, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """수집·CUDA Graph 전용 순전파: forward_phi와 동치이면서 수집에서 쓰지 않는 헤드(value_pub, value_pub_hl, value_aux, surv_head)를 생략한다."""
        rec = self._recycle(b) if self.cfg.recycle else None
        cand_add = None if rec is None else rec["cand"]
        if self.cfg.unified_cand:
            act = self._cand_act(b, cand_add)
            e, ctx, g, c_ctx = self._encode_checked(b, rec, act)
            logits, _ = self._cand_logits(b, e, ctx, g, cand_add, c_ctx=c_ctx, act=act)
        else:
            e, ctx, g = self._encode_checked(b, rec)
            logits, _ = self._cand_logits(b, e, ctx, g, cand_add)
        x = self._value_in(b, e, g)
        value = _split(self.value_mlp, self.value_mlp_m, x, b["macro"])
        if self.cfg.value_hl and not getattr(self, "_hl_zero", False):
            z = _split(self.value_hl, self.value_hl_m, x.detach() if self.cfg.hl_detach else x, b["macro"], self.cfg.hl_bins)
            v_hl = z.float().softmax(-1) @ self.hl_centers
            value = value + self.hl_beta.to(value.dtype) * (v_hl.to(value.dtype) - value)
        return logits, value, self.phi_mlp(g).squeeze(-1)

    # 2026-11-16（愚者决策记录第 26 条）：forward_all 保持换引擎前的写法，不调下面的 _encode_checked / _cand_logits / _value_in。
    # 局面复制分支把它拆成这几个函数后，学习端 torch.compile（dynamic=True、打包注意力）编出的反向在主干最后一层 norm 上
    # 给出非有限梯度（同一批数据 12 个小批里 9 个；不编译时全部有限），训练每版六七成的梯度步被跳过。拆分只留给推理专用的 forward_infer。
    def forward_all(self, b: dict, *, private_value: bool = False, skip_aux: bool = False, export_public: bool = False,
                    ppo: bool = False, room_rows: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict]:
        """forward_phi 再加学习端要的附加输出（决策记录 261）：v_scalar 数值价值头、hl_logits 分类价值头、aux 战斗短程辅助头（没打开的不给）。"""
        if bool(b.get("attend", False)) != self.cfg.macro_attend:
            raise RuntimeError(f"组批的局外注意力扩展（attend={b.get('attend', False)}）与网络配置 macro_attend={self.cfg.macro_attend} 不一致（决策记录 262）")
        rec = self._recycle(b) if self.cfg.recycle else None
        if self.cfg.unified_cand:       # 架构 1：动作嵌入先算（候选记录要用），编码器多给候选的上下文表示 c_ctx
            act = self._cand_act(b, None if rec is None else rec["cand"])
            e, ctx, g, c_ctx = self._encode(b, rec, act)
        else:
            e, ctx, g = self._encode(b, rec)
        d = e.shape[1]
        B, K = b["core_idx"].shape
        vs = self.cfg.vocab_size

        # 候选打分：引用核心记录用其上下文表示，否则用记录自身的嵌入
        ref_table = torch.cat([ctx.to(e.dtype), e], 0)                            # [2S, d]
        def gather_ref(idx):
            return torch.where((idx >= 0)[:, None], self._take(ref_table, idx.clamp(min=0)), self.none_ref)
        ci = b["cand_ints"]
        ha, hb = gather_ref(b["cand_a"]), gather_ref(b["cand_b"])
        if self.cfg.unified_cand:
            zc = torch.cat([ha, hb, act + c_ctx.to(act.dtype), self._take(g, b["cand_step"])], -1)
        else:
            act = self.act_emb(ci[:, 0].clamp(0, self.cfg.n_actions - 1)) + self._vemb("cand_id_emb", ci[:, 3].clamp(0, vs - 1)) + self.cand_feat(b["cand_feats"][:, :4]) + self._cand_tail(b["cand_feats"][:, 4:8], ci[:, 0])
            if self.cfg.obs_v19 and b["cand_feats"].shape[1] >= 12:
                act = act + self.cand_v19(b["cand_feats"][:, 8:12])
            if self.cfg.obs_v26 and b["cand_feats"].shape[1] >= 14:
                act = act + self.cand_v26(b["cand_feats"][:, 12:14])
            if rec is not None:     # 回灌：候选自己的动作嵌入加上第一遍对它的看法
                act = act + rec["cand"].to(act.dtype)
            act = act + self._cand_v29(b, act)
            if self.cfg.domain_calc:    # Proposal 3(_cand_act와 같은 순서)
                act = act + self.dc.cand_add(b, act)
            if self.cfg.tactical_calc:  # Rust 전술 계산기(_cand_act와 같은 순서)
                act = act + self.tc.cand_add(b, act)
            if self.cfg.typed_stem:     # V4-B 후보 핵심 열 PLE(_cand_act와 같은 순서)
                act = act + self._cand_stem(b).to(act.dtype)
            zc = torch.cat([ha, hb, act, self._take(g, b["cand_step"])], -1)
        cmac = b["macro"][b["cand_step"]]
        score = _split(self.cand_mlp, self.cand_mlp_m, zc, cmac)
        fh = None
        if self.cfg.future_head:    # 未来读数头：读数 detach 后经 fh_res 加到战斗候选的打分上（局外候选不加）
            fh = self.fh_pred(zc.detach() if self.cfg.fh_detach else zc)
            res = self.fh_res(fh.detach()).squeeze(-1)
            score = score + torch.where(cmac, torch.zeros_like(res), res).to(score.dtype)
        if self.cfg.cand_attn:      # 候选之间的注意力（清零初始化的残差）
            score = score + self._cand_attn(b, zc, ctx, cmac).to(score.dtype)
        if self.cfg.cand_zero_sum:  # 架构 2：每步有效候选的打分减去本步平均
            score = _zero_sum(score, b["cand_step"], B)
        width = b["width_ref"].shape[0] if "width_ref" in b else b["width"]
        logits = score.new_full((B, width), float("-inf")).index_put((b["cand_step"], b["cand_slot"]), score)
        # 没有候选的行（已结束的对局）保留一个占位，避免整行为 -inf
        logits = torch.where((~b["has_cand"])[:, None] & (torch.arange(logits.shape[1], device=e.device) == 0), 0.0, logits)

        extra = {}
        if not skip_aux:
            if self.cfg.combat_aux_v5:
                extra["aux_v5"] = self.value_aux_v5(g.detach() if self.cfg.combat_aux_v5_detach else g)
            if self.cfg.cand_room_head:
                # zc 끝 두 블록은 [후보 문맥, 전역 표현]이다.
                # PPO는 행마다 한 후보만 읽는다. 불리언 필터 없이 출력 크기를 B로 고정한다.
                feat = (zc.detach() if self.cfg.cand_room_detach else zc)[:, 2 * d:]
                if room_rows is not None and feat.shape[0]:
                    feat = feat.index_select(0, room_rows.clamp_min(0))
                room = self.cand_room(torch.cat((feat[:, d:], feat[:, :d]), -1))
                if room_rows is not None and not feat.shape[0]:
                    room = room.sum(0).expand(B, -1)
                extra["cand_room"] = room
            if self.cfg.combat_hp_dist:     # 공개 표현 g만 읽는다(비공개 토큰을 섞지 않아 추론에서도 같은 값)
                extra["hp_dist"] = self.hp_dist_head(g.detach() if self.cfg.combat_hp_dist_detach else g)
        if export_public:
            if self.cfg.survival_head and not skip_aux:
                extra["surv"] = self.surv_logits(g.detach(), b["macro"])
            return logits, self.value_pub(g).squeeze(-1), None, extra

        # 价值：全局表示 + 抽牌堆顶部的特权汇总（按真实位置加权，顶部权重大）
        top = e.new_zeros(B, d).index_add_(0, b["draw_step"], self._take(e, b["draw_tok"]) * b["draw_w"][:, None]) / b["draw_wsum"][:, None]
        priv = self.priv_proj(top)
        priv = self._add_privileged_rows(b, priv)
        if self.cfg.future_content and b.get("fut_tok") is not None and b["fut_tok"].numel():     # 整局预生成内容（决策记录 259）
            fid = self._take(b["tok_ints"][:, 1], b["fut_tok"]).clamp(0, vs - 1)
            h = F.gelu(self.fut_in(torch.cat([self.fut_emb(fid), self.fut_slot(b["fut_code"].clamp(0, FUT_CODES - 1))], -1)))
            pooled = h.new_zeros(B, h.shape[1]).index_add_(0, b["fut_step"], h * b["fut_w"][:, None].to(h.dtype))      # 按步平均
            priv = priv + self.fut_out(pooled).to(priv.dtype)
        if self.cfg.oracle and b.get("orc_tok") is not None and b["orc_tok"].numel():       # 预知记录（决策记录 280）
            oid = self._take(b["tok_ints"][:, 1], b["orc_tok"]).clamp(0, vs - 1)
            h = F.gelu(self.orc_in(torch.cat([self.orc_emb(oid), self.orc_slot(b["orc_slot"].clamp(0, ORC_SLOTS - 1)),
                                              self.orc_sub(b["orc_sub"].clamp(0, ORC_SUBS - 1))], -1)))
            pooled = h.new_zeros(B, h.shape[1]).index_add_(0, b["orc_step"], h * b["orc_w"][:, None].to(h.dtype))
            priv = priv + self.orc_out(pooled).to(priv.dtype)
        x = torch.cat([g, priv], -1)
        value = _split(self.value_mlp, self.value_mlp_m, x, b["macro"])
        if self.cfg.public_value_head:
            g_pub = g.detach() if self.cfg.pub_val_stop_grad else g
            extra["v_pub"] = self.value_pub(g_pub).squeeze(-1)
            if self.cfg.public_value_hl and self.cfg.value_hl:
                logits_pub = self.value_pub_hl(g_pub)
                extra["v_pub_hl_logits"] = logits_pub
                extra["v_pub_hl"] = logits_pub.float().softmax(-1) @ self.hl_centers
        if self.cfg.value_hl:
            z = _split(self.value_hl, self.value_hl_m, x.detach() if self.cfg.hl_detach else x, b["macro"], self.cfg.hl_bins)
            v_hl = z.float().softmax(-1) @ self.hl_centers
            extra["v_scalar"], extra["hl_logits"] = value, z
            value = value + self.hl_beta.to(value.dtype) * (v_hl.to(value.dtype) - value)     # hl_beta 为 0 时与数值头逐位相同
        if self.cfg.combat_aux:
            extra["aux"] = self.value_aux(x)
        if fh is not None:
            extra["fh"] = fh        # [候选行, fh_dims]，行序同 cand_step / cand_slot
        if self.cfg.survival_head and not (ppo and self.cfg.survival_mode == "hazard"):  # [B, 4 + SURV_BINS] 앞 4개 마일스톤, 뒤는 사망 층 또는 조건부 위험률
            extra["surv"] = self.surv_logits(g.detach() if self.cfg.survival_mode == "hazard" else g, b["macro"])
        extra["g"] = g      # 主干的全局表示（跳过稳赢战斗的结果头读它的 detach 副本，见 CombatOutcomeHeads）
        if rec is not None:
            extra["rcy_l1"] = rec["l1"]     # 第一遍的对数几率（学习端据此记“回灌改了多少”）
        if self.cfg.public_value_head and not self.training and not private_value:
            value = extra["v_pub"]
        return logits, value, self.phi_mlp(g).squeeze(-1), extra

    def surv_logits(self, g: torch.Tensor, macro: torch.Tensor | None = None) -> torch.Tensor:
        if self.cfg.survival_split_ooc:
            if macro is None:
                raise ValueError("survival_split_ooc=True에는 macro 마스크가 필요하다")
            return _split(self.surv_head, self.surv_head_m, g, macro, SURV_MILESTONES + SURV_BINS)
        return self.surv_head(g)

    def forward_infer(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """推理专用的前向（搜索、评测；2026-11-16，tools/pimc_infer.py）：只算策略对数几率与价值，与 forward 的这两项逐位相同。
        不算牌组打分、战斗辅助头这些只给学习端的输出；分类价值头只在 hl_beta 不为 0 时算（为 0 时 value + 0 ×（v_hl − value）就是 value）。
        hl_beta 是否为 0 由 infer_ready() 读一次记下（显卡上每次读要等显卡）；没调过 infer_ready 时照常算分类头。"""
        rec = self._recycle(b) if self.cfg.recycle else None
        cand_add = None if rec is None else rec["cand"]
        if self.cfg.unified_cand:       # 架构 1：与 forward_all 同样先算动作嵌入，编码器多给 c_ctx
            act = self._cand_act(b, cand_add)
            e, ctx, g, c_ctx = self._encode_checked(b, rec, act)
            logits, _ = self._cand_logits(b, e, ctx, g, cand_add, c_ctx=c_ctx, act=act)
        else:
            e, ctx, g = self._encode_checked(b, rec)
            logits, _ = self._cand_logits(b, e, ctx, g, cand_add)
        if self.cfg.public_value_head:
            return logits, self.value_pub(g.detach() if self.cfg.pub_val_stop_grad else g).squeeze(-1)
        x = self._value_in(b, e, g)
        value = _split(self.value_mlp, self.value_mlp_m, x, b["macro"])
        if self.cfg.value_hl and not getattr(self, "_hl_zero", False):
            z = _split(self.value_hl, self.value_hl_m, x, b["macro"], self.cfg.hl_bins)
            v_hl = z.float().softmax(-1) @ self.hl_centers
            value = value + self.hl_beta.to(value.dtype) * (v_hl.to(value.dtype) - value)
        return logits, value

    def infer_ready(self) -> "PolicyValueNet":
        """推理前调一次（权重换过之后再调）：记下 hl_beta 是否为 0，forward_infer 据此跳过分类价值头。"""
        self._hl_zero = bool(not self.cfg.value_hl or float(self.hl_beta) == 0.0)
        return self

    def _encode_checked(self, b: dict, rec: dict | None = None, act: torch.Tensor | None = None):
        if bool(b.get("attend", False)) != self.cfg.macro_attend:
            raise RuntimeError(f"组批的局外注意力扩展（attend={b.get('attend', False)}）与网络配置 macro_attend={self.cfg.macro_attend} 不一致（决策记录 262）")
        self._check_dedup(b)
        return self._encode(b, rec, act)

    def _check_dedup(self, b: dict) -> None:
        """추론 진입의 중복 제거 대조(평가·브리지 리팩토링 W1-7): 로더(infer.load_net, sts2eval.load_policy)가 붙인 action_dedup과
        배치의 dedup이 다르면 예외. 속성이 없는 망(학습·수집)은 검사하지 않는다. forward_all·forward_phi(컴파일 경로)는 거치지 않는다."""
        want = getattr(self, "action_dedup", None)
        if want is not None and b.get("dedup", "off") != want:
            raise RuntimeError(f"组批的动作去重（dedup={b.get('dedup', 'off')!r}）与网络载入时的 action_dedup={want!r} 不一致："
                               "collate_ragged(..., dedup=net.action_dedup)로 조립한다")

    def _cand_v29(self, b: dict, act: torch.Tensor):
        """格式 29 的候选新列 14–19（ModelConfig.obs_v29）：战斗内、战斗外各一块（按这一行是不是局外决策分），经 cand_v29 加到动作嵌入；没打开时为 0。"""
        if not self.cfg.obs_v29 or b["cand_feats"].shape[1] < 14 + V29_CF:
            return 0
        cf29 = b["cand_feats"][:, 14:14 + V29_CF]
        mac = b["macro"][b["cand_step"]].to(cf29.dtype)[:, None]
        return self.cand_v29(torch.cat([cf29 * (1 - mac), cf29 * mac], -1)).to(act.dtype)

    def _recycle(self, b: dict) -> dict:
        """回灌（ModelConfig.recycle）的第一遍：不反传梯度跑一遍编码与候选打分，得到回灌特征；返回第二遍要加的量（经清零初始化的 rcy_ 各层，带梯度）
        与第一遍的对数几率。每个候选 6 维：概率、对数概率 / 8、与本步最高分之差 / 8、是不是本步首选、本步的熵、本步最大概率；
        每一步 4 维：熵、最大概率、前两名概率之差、ln(候选数) / 3。全部只来自策略自己的输出（价值不回灌，见 ModelConfig.recycle）。
        不用布尔下标（会让主机等显卡）：没有引用的候选把加量乘 0、加到第 0 条记录上。"""
        with torch.no_grad():
            if self.cfg.unified_cand:
                act1 = self._cand_act(b)
                e1, ctx1, g1, c1 = self._encode(b, None, act1)
                lg1, _ = self._cand_logits(b, e1, ctx1, g1, c_ctx=c1, act=act1)
            else:
                e1, ctx1, g1 = self._encode(b)
                lg1, _ = self._cand_logits(b, e1, ctx1, g1)
            lg = lg1.float()
            lp = torch.log_softmax(lg, -1)
            p = lp.exp()
            ent = -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(-1)
            top = p.topk(min(2, p.shape[1]), -1).values
            p1 = top[:, 0]
            p2 = top[:, 1] if top.shape[1] > 1 else torch.zeros_like(p1)
            ncand = torch.isfinite(lg).sum(-1).clamp(min=1).float()
            fs = torch.stack([ent, p1, p1 - p2, torch.log(ncand) / 3], -1)
            cs, sl = b["cand_step"], b["cand_slot"]
            pc = p[cs, sl]
            fc = torch.stack([pc, lp[cs, sl].clamp(min=-20.0) / 8, (lg[cs, sl] - lg.max(-1).values[cs]).clamp(min=-20.0) / 8,
                              (pc >= p1[cs] - 1e-6).float(), ent[cs], p1[cs]], -1)
            S = e1.shape[0]
            a, bb = b["cand_a"], b["cand_b"]
            va, vb = (a >= 0)[:, None].float(), (bb >= 0)[:, None].float()
            tok = torch.cat([torch.where(a >= 0, a % S, torch.zeros_like(a)), torch.where(bb >= 0, bb % S, torch.zeros_like(bb))])
        add = torch.cat([self.rcy_a(fc) * va, self.rcy_b(fc) * vb])
        return {"tok": tok, "tok_add": add, "pool": self.rcy_p(fs), "cand": self.rcy_c(fc), "l1": lg1.detach()}

    def _cand_logits(self, b: dict, e: torch.Tensor, ctx: torch.Tensor, g: torch.Tensor, cand_add: torch.Tensor | None = None,
                     c_ctx: torch.Tensor | None = None, act: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """候选打分 → [B, width] 的对数几率（没有的位置为 -inf），以及未来读数头的读数（没打开为 None）。
        架构 1（unified_cand）：c_ctx 为编码器给的候选上下文表示，act 为编码前算好的动作嵌入（不再重算；不给时按 cand_add 现算）。"""
        B, K = b["core_idx"].shape

        # 候选打分：引用核心记录用其上下文表示，否则用记录自身的嵌入
        ref_table = torch.cat([ctx.to(e.dtype), e], 0)                            # [2S, d]
        def gather_ref(idx):
            return torch.where((idx >= 0)[:, None], self._take(ref_table, idx.clamp(min=0)), self.none_ref)
        ha, hb = gather_ref(b["cand_a"]), gather_ref(b["cand_b"])
        if act is None:
            act = self._cand_act(b, cand_add)
        if self.cfg.unified_cand:
            act = act + c_ctx.to(act.dtype)
        zc = torch.cat([ha, hb, act, self._take(g, b["cand_step"])], -1)
        cmac = b["macro"][b["cand_step"]]
        score = _split(self.cand_mlp, self.cand_mlp_m, zc, cmac)
        fh = None
        if self.cfg.future_head:    # 未来读数头：读数 detach 后经 fh_res 加到战斗候选的打分上（局外候选不加）
            fh = self.fh_pred(zc.detach() if self.cfg.fh_detach else zc)
            res = self.fh_res(fh.detach()).squeeze(-1)
            score = score + torch.where(cmac, torch.zeros_like(res), res).to(score.dtype)
        if self.cfg.cand_attn:      # 候选之间的注意力（清零初始化的残差）
            score = score + self._cand_attn(b, zc, ctx, cmac).to(score.dtype)
        if self.cfg.cand_zero_sum:  # 架构 2：每步有效候选的打分减去本步平均（与 forward_all 相同）
            score = _zero_sum(score, b["cand_step"], B)
        width = b["width_ref"].shape[0] if "width_ref" in b else b["width"]
        logits = score.new_full((B, width), float("-inf")).index_put((b["cand_step"], b["cand_slot"]), score)
        # 没有候选的行（已结束的对局）保留一个占位，避免整行为 -inf
        logits = torch.where((~b["has_cand"])[:, None] & (torch.arange(logits.shape[1], device=e.device) == 0), 0.0, logits)
        return logits, fh

    def _cand_attn(self, b: dict, zc: torch.Tensor, ctx: torch.Tensor, cmac: torch.Tensor) -> torch.Tensor:
        """候选之间的注意力头（ModelConfig.cand_attn）→ 每个候选行的打分残差 [C]（ca_out / ca_out_m 清零时恒为 0）。
        候选行按 (cand_step, cand_slot) 铺成 [B, W, d]，同一步的有效候选互相注意（不跨步），再对本步的核心记录上下文 ctx[core_idx] 做交叉注意力。
        掩码用加性偏置：无效的键为 −inf；动作去重（组批的 cand_mult）时代表候选的键另加 ln(等价类大小)，
        与不去重时重复候选各占一份注意力的结果相同。没有有效候选的行（has_cand 为假、填充位置）改为对整行均匀注意，
        没有核心记录的步只看一个占位键、输出乘 0：整个前向、反向都没有全 −inf 的行（不出 NaN），也没有 nonzero、item 这类主机同步。"""
        x = self.ca_in(zc)
        mult = b.get("cand_mult")
        groups = b.get("ca_groups")
        edge = self._ca_edge_inputs(b) if self.cfg.cand_edge_bias else None
        if groups is not None:      # 组批线程分好的桶（cand_attn_meta）：每个桶各自铺成 [B_b, W_b, d]，算完按 c_idx 拼回 [C, d]
            f = None
            tail = b.get("ca_tail")
            if isinstance(tail, dict):
                x = F.pad(x, (0, 0, 0, 2))
                if mult is not None:
                    mult = F.pad(mult, (0, 2), value=1)
                if edge is not None:
                    edge = tuple(torch.cat((t, t.new_zeros((2, *t.shape[1:])))) for t in edge)
            for g in groups:
                if g is None:
                    continue
                if isinstance(g, CaTail):       # 尾桶（eager=True，形状随批变化，至多一个）：放到固定桶之后，即时执行
                    tail = g
                    continue
                f = self._ca_group(f, x, mult, g, ctx, edge)
            if isinstance(tail, dict):
                f = self._ca_group(f, x, mult, tail, ctx, edge)[:-2]
            elif tail is not None:        # 断图的调用不放在循环里（Dynamo 不支持循环内断图，会整个函数退回即时执行）
                f = self._ca_stack_eager(f, x, mult, tail, ctx, edge)
            if f is None:       # 没有候选行
                f = x.new_zeros(x.shape)
        else:
            f = self._ca_dense(x, b, mult, ctx, edge)
        # 两个输出层都是 d → 1，各算全部行再按 cmac 取（与 _split 相同）
        return torch.where(cmac, self.ca_out_m(f).squeeze(-1), self.ca_out(f).squeeze(-1))

    def _ca_dense(self, x: torch.Tensor, b: dict, mult, ctx: torch.Tensor, edge=None) -> torch.Tensor:
        """没有分桶（ca_groups 为 None：采集、评测、CPU）时整批一次过 _ca_stack，候选按步压到连续位置 0..n_cand − 1
        （步内按原 cand_slot 的先后），宽度 W = 本批去重后的最大候选数，而不是铺到原槽位 cand_slot ∈ [0, b["width"])：
        b["width"] 是去重之前的最大候选数（可到 64–194，去重后最多只有 12–20），B × W² 的自注意力与成对关系特征大多算在空位上。
        候选头与位置无关（没有位置编码；架构 2 的成对偏置只看两两候选的特征，键偏置只看本行），压缩不改变结果（fp32 下差 < 1e-5，只是求和顺序不同）。
        多一次读 max n_cand（主机同步）。没有候选行时返回 [0, d]。"""
        C = x.shape[0]
        if C == 0:
            return x.new_zeros(x.shape)
        cs, sl = b["cand_step"], b["cand_slot"]
        B = b["core_idx"].shape[0]
        if b.get("ca_dense_flat") is not None:
            width = b["dense_width_ref"].shape[0] if "dense_width_ref" in b else b["ca_dense_W"]
            return self._ca_stack(x, b["ca_dense_flat"], B, width, mult, b["core_idx"], b["core_mask"], ctx, edge)
        dev = x.device
        nc = torch.zeros(B, dtype=torch.long, device=dev).index_add_(0, cs, torch.ones_like(cs))
        coff = torch.zeros(B + 1, dtype=torch.long, device=dev)
        coff[1:] = torch.cumsum(nc, 0)
        order = torch.argsort(cs * b["width"] + sl)       # 按 (步, 原槽位) 排序：键互不相同
        rank = torch.empty_like(cs).index_copy_(0, order, torch.arange(C, device=dev) - coff[cs[order]])
        W = max(int(nc.max()), 1)
        return self._ca_stack(x, cs * W + rank, B, W, mult, b["core_idx"], b["core_mask"], ctx, edge)

    def _ca_edge_inputs(self, b: dict):
        """架构 2（cand_edge_bias）成对关系偏置要的逐候选输入：(cand_a, cand_b, 动作类型, 候选词表 ID, [费用, 总伤害, 格挡] [C, 3])。
        候选特征列数不够（旧格式）时缺的列按 0。"""
        cf = b["cand_feats"]
        cols = [cf[:, j] if cf.shape[1] > j else cf.new_zeros(cf.shape[0]) for j in (0, 6, 8)]
        ci = b["cand_ints"]
        return (b["cand_a"], b["cand_b"], ci[:, 0], ci[:, 3], torch.stack(cols, -1))

    def _ca_group(self, f, x: torch.Tensor, mult, g: dict, ctx: torch.Tensor, edge=None) -> torch.Tensor:
        """一个桶：取出本桶的候选行，过 _ca_stack，按 c_idx 写回 f [C, d]（f 为 None 时新建）。"""
        ci_ = g["c_idx"]
        eg = tuple(torch.index_select(t, 0, ci_) for t in edge) if edge is not None else None
        rows = g["b_ref"].shape[0] if "b_ref" in g else g["B"]
        width = g["w_ref"].shape[0] if "w_ref" in g else g["W"]
        fg = self._ca_stack(torch.index_select(x, 0, ci_), g["flat"], rows, width,
                            torch.index_select(mult, 0, ci_) if mult is not None else None, g["core_idx"], g["core_mask"], ctx, eg)
        if f is None:       # 类型随 ca_norm 的输出（自动混合精度下是 fp32，与不分桶时相同）
            f = fg.new_zeros(x.shape[0], fg.shape[1])
        return f.index_copy(0, ci_, fg)        # 不原地：各桶的 c_idx 互不相交、合起来正好是全部候选行

    def _ca_stack_eager(self, f, x: torch.Tensor, mult, g: dict, ctx: torch.Tensor, edge=None) -> torch.Tensor:
        """尾桶（cand_attn_meta 的 eager=True，≈ 0.8% 的步）：与 _ca_group 同一套计算，但不进 torch.compile 的图。
        尾桶的 (W, K) 按本批实际最大值取、每批都不同，编进图里每换一个形状就要重新编译（实测 42–75 秒一次）；
        这里 Dynamo 遇到它就断开图、即时执行，自动求导照常（梯度与图内算的相同），写回 f 也在这里做；g 是 CaTail（不是 dict），
        Dynamo 不展开它、不给里面的张量加形状守卫，尾桶的形状不进任何一张图、也不进任何守卫。
        torch.compiler.disable 在建第一个 CaTail 时才套上（_install_ca_eager，免得导入 model 就导入 torch._dynamo）。"""
        return self._ca_group(f, x, mult, g, ctx, edge) if len(g) else f

    def _ca_stack(self, x: torch.Tensor, flat: torch.Tensor, B: int, W: int, mult, ci: torch.Tensor | None, cm: torch.Tensor | None, ctx: torch.Tensor,
                  edge=None) -> torch.Tensor:
        """_cand_attn 的主体：候选行 x [n, d] 按 flat 铺成 [B, W, d]，过 ca_blocks 与 ca_norm，再按 flat 取回 [n, d]。
        ci / cm 为这 B 步的核心记录下标与掩码 [B, K]（cand_attn_cross 关时不读，可为 None：cand_attn_meta(cross=False) 的桶不带）；
        mult 为各行的等价类大小（动作去重）或 None；edge 为架构 2 成对关系偏置的逐行输入（_ca_edge_inputs 按行取出的部分）或 None。"""
        d = x.shape[-1]
        X = x.new_zeros(B * W, d).index_copy(0, flat, x).view(B, W, d)
        valid = torch.zeros(B * W, dtype=torch.bool, device=x.device).index_fill(0, flat, True).view(B, W)
        kb = x.new_full((B * W,), float("-inf")).index_copy(0, flat, torch.log(mult).to(x.dtype) if mult is not None else x.new_zeros(flat.shape[0]))
        self_bias = torch.where(valid[:, None, :, None], kb.view(B, 1, 1, W), torch.zeros((), dtype=x.dtype, device=x.device))     # [B, 1, W, W]
        if edge is not None:        # 架构 2：成对关系偏置 [B, H, W, W]，无效的对为 0（无效键仍是 −inf、无效查询行仍是 0，不出 NaN）
            self_bias = self_bias + self._ca_edge_bias(edge, flat, B, W, valid, x.dtype).to(self_bias.dtype)
        kv = cross_bias = has_core = None
        if self.cfg.cand_attn_cross:
            if ci is None or cm is None:
                raise RuntimeError("cand_attn_cross=True 的网络需要候选桶的 core_idx / core_mask（组批时 cand_attn_meta 要给 cross=True）")
            K = ci.shape[1]
            has_core = cm.any(1)
            kv = torch.cat([self._take(ctx, ci.reshape(-1)).view(B, K, d), ctx.new_zeros(B, 1, d)], 1)      # 末尾一个占位键：只在没有核心记录的步打开
            ninf = torch.full((), float("-inf"), dtype=x.dtype, device=x.device)
            zero = torch.zeros((), dtype=x.dtype, device=x.device)
            cross_bias = torch.where(torch.cat([cm, ~has_core[:, None]], 1), zero, ninf)[:, None, None, :]     # [B, 1, 1, K + 1]
            has_core = has_core.to(x.dtype)[:, None, None]
        for blk in self.ca_blocks:
            X = blk(X, self_bias, kv, cross_bias, has_core)
        X = self.ca_norm(X)
        return torch.index_select(X.reshape(B * W, -1), 0, flat)

    def _ca_edge_bias(self, edge, flat: torch.Tensor, B: int, W: int, valid: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        """架构 2 的成对关系偏置 E [B, H, W, W]：逐行输入按 flat 铺成 [B, W]（无效位置：A、B、动作填 −1，词表 ID 填 0，费用 / 伤害 / 格挡填 0），
        两两比较得 7 维特征（同一 A、同一 B、同一动作、同一 ID（> 0）、费用之和、总伤害之和、格挡之和），无效的对清零后过 ca_edge_mlp，
        输出再乘有效对的掩码（无效的对恰为 0）。ca_edge_mlp 最后一层清零时 E 恒为 0。"""
        ea, eb, eact, ecid, ecf = edge
        dev = flat.device

        ids = torch.stack((ea, eb, eact, ecid), dim=-1).long()
        padded = ids.new_full((B * W, 4), -1)
        padded[:, 3].zero_()
        a_w, b_w, act_w, cid_w = padded.index_copy_(0, flat, ids).view(B, W, 4).unbind(-1)
        cf_w = torch.zeros(B * W, 3, dtype=dt, device=dev).index_copy(0, flat, ecf.to(dt)).view(B, W, 3)
        cost_w, dmg_w, blk_w = cf_w.unbind(-1)
        same_a = ((a_w[:, :, None] >= 0) & (a_w[:, :, None] == a_w[:, None, :])).to(dt)
        same_b = ((b_w[:, :, None] >= 0) & (b_w[:, :, None] == b_w[:, None, :])).to(dt)
        same_act = ((act_w[:, :, None] >= 0) & (act_w[:, :, None] == act_w[:, None, :])).to(dt)
        same_id = ((cid_w[:, :, None] > 0) & (cid_w[:, :, None] == cid_w[:, None, :])).to(dt)
        cost_sum = cost_w[:, :, None] + cost_w[:, None, :]
        dmg_sum = dmg_w[:, :, None] + dmg_w[:, None, :]
        blk_sum = blk_w[:, :, None] + blk_w[:, None, :]
        pv = (valid[:, :, None] & valid[:, None, :]).to(dt)          # [B, W, W]
        feat = torch.stack([same_a, same_b, same_act, same_id, cost_sum, dmg_sum, blk_sum], -1) * pv[..., None]
        e = self.ca_edge_mlp(feat)                                    # [B, W, W, H]
        return e.permute(0, 3, 1, 2) * pv[:, None].to(e.dtype)

    def _add_privileged_rows(self, b, priv):
        if b.get("priv_enc") is None:
            return priv
        if b.get("priv_scratch", False):
            priv = F.pad(priv, (0, 0, 0, 1))
        vs = self.cfg.vocab_size
        d = priv.shape[-1]
        pe = self._vemb("id_emb", b["priv_enc"].clamp(0, vs - 1)).reshape(-1, 2 * d)
        priv = priv.index_add(0, b["priv_enc_step"], self.priv_enc(pe).to(priv.dtype))
        pr = self._vemb("id_emb", self._take(b["tok_ints"][:, 1], b["roll_tok"]).clamp(0, vs - 1))
        priv = priv.index_add(0, b["roll_step"], self.priv_roll(pr).to(priv.dtype))
        return priv[:-1] if b.get("priv_scratch", False) else priv

    def _value_in(self, b: dict, e: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """价值头的输入 [B, 2d]：全局表示 + 特权汇总。"""
        d = e.shape[1]
        B = b["core_idx"].shape[0]
        vs = self.cfg.vocab_size
        # 价值：全局表示 + 抽牌堆顶部的特权汇总（按真实位置加权，顶部权重大）
        top = e.new_zeros(B, d).index_add_(0, b["draw_step"], self._take(e, b["draw_tok"]) * b["draw_w"][:, None]) / b["draw_wsum"][:, None]
        priv = self.priv_proj(top)
        priv = self._add_privileged_rows(b, priv)
        if self.cfg.future_content and b.get("fut_tok") is not None and b["fut_tok"].numel():     # 整局预生成内容（决策记录 259）
            fid = self._take(b["tok_ints"][:, 1], b["fut_tok"]).clamp(0, vs - 1)
            h = F.gelu(self.fut_in(torch.cat([self.fut_emb(fid), self.fut_slot(b["fut_code"].clamp(0, FUT_CODES - 1))], -1)))
            pooled = h.new_zeros(B, h.shape[1]).index_add_(0, b["fut_step"], h * b["fut_w"][:, None].to(h.dtype))      # 按步平均
            priv = priv + self.fut_out(pooled).to(priv.dtype)
        if self.cfg.oracle and b.get("orc_tok") is not None and b["orc_tok"].numel():       # 预知记录（决策记录 280）
            oid = self._take(b["tok_ints"][:, 1], b["orc_tok"]).clamp(0, vs - 1)
            h = F.gelu(self.orc_in(torch.cat([self.orc_emb(oid), self.orc_slot(b["orc_slot"].clamp(0, ORC_SLOTS - 1)),
                                              self.orc_sub(b["orc_sub"].clamp(0, ORC_SUBS - 1))], -1)))
            pooled = h.new_zeros(B, h.shape[1]).index_add_(0, b["orc_step"], h * b["orc_w"][:, None].to(h.dtype))
            priv = priv + self.orc_out(pooled).to(priv.dtype)
        return torch.cat([g, priv], -1)


POWER, CREATURE, RELIC, ORB, MOVE, SPHERE_CELL, ROUTE_SUMMARY, COMBAT_STAT, MAP_NODE = 3, 2, 5, 7, 10, 11, 14, 15, 8     # 记录类型（sts2env.protocol.TokenKind）
GLOBAL, CARD, SELECTED_CARD = 1, 4, 13      # v4 유형별 스템의 PLE 그룹용
MINIGAME_CELL, BUY = 18, 14      # 候选类型（sts2env.protocol.ActionKind）
OPTION = 9              # 记录类型：选项


def _split_v11(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把观测格式版本 11 起新增的特征位置从记录特征里拆出来：返回（这些位置清零后的特征，只有这些位置的特征）。
    新位置：能力 2（界面数值），招式 14（塞牌张数），玩家生物 18、19（手牌自伤、额外格挡；生物特征 5 为是否玩家），战斗计数记录的全部特征；
    版本 12 加招式 15–17（给自己、给队友的力量，获得的格挡）：feat_v11 的这几列以前没有输入、一直为 0，上线时输出不变。"""
    cols = torch.arange(tf.shape[1], device=tf.device)
    player = (kind == CREATURE) & (tf[:, 5] > 0)
    m = (((kind == POWER)[:, None] & (cols == 2)) | ((kind == MOVE)[:, None] & (cols >= 14) & (cols <= 17))
         | (player[:, None] & ((cols == 18) | (cols == 19))) | (kind == COMBAT_STAT)[:, None])
    return tf.masked_fill(m, 0.0), tf * m


def _split_v19(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """观测格式版本 19 新增的特征位置：选项记录 8–11、16–19（事件选项上整个事件的 DynamicVars，走 feat_v19；别的选项这几列为 0）。"""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (kind == OPTION)[:, None] & (((cols >= 8) & (cols <= 11)) | (cols >= 16))
    return tf.masked_fill(m, 0.0), tf * m


def _split_v18(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """观测格式版本 18 新增的特征位置：地图节点 16–18（问号房实际概率，走 map_v18）。滑脚木桥候选池记录的 18 不拆：整条记录乘门控。"""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (kind == MAP_NODE)[:, None] & (cols >= 16) & (cols <= 18)
    return tf.masked_fill(m, 0.0), tf * m


def _split_v17(tf: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    """观测格式版本 17 新增的特征位置：能力记录 7（在所属生物能力列表里的先后，走 pw_order）。回手资格记录的 19 不拆：整条记录乘门控。"""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (kind == POWER)[:, None] & (cols == 7)
    return tf.masked_fill(m, 0.0), tf * m


def _split_v16(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """观测格式版本 16 新增的特征位置：选项记录 12–15（12–14 走 feat_v16；15 是换回遗物的词表 ID，经 gain_tok / gain_id 另走，这里只是从原映射里拿掉）。"""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (kind == OPTION)[:, None] & (cols >= 12) & (cols <= 15)
    return tf.masked_fill(m, 0.0), tf * m


def _split_v15(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """观测格式版本 15 新增的特征位置：充能球 3（回合结束时被动结算几次）、占卜格子 16–19（物品大小、还剩几格、物品清单）、能力 4–6（能力自己的数值、本回合已触发）。"""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (((kind == ORB)[:, None] & (cols == 3)) | ((kind == SPHERE_CELL)[:, None] & (cols >= 16))
         | ((kind == POWER)[:, None] & (cols >= 4) & (cols <= 6)))
    return tf.masked_fill(m, 0.0), tf * m


def _split_v14(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """观测格式版本 14 新增的特征位置：遗物 3–7（蜡制、失效、激活、本场已触发、融化顺序）、战斗计数 19（再打一张牌新增的自伤）。"""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = ((kind == RELIC)[:, None] & (cols >= 3) & (cols <= 7)) | ((kind == COMBAT_STAT)[:, None] & (cols == 19))
    return tf.masked_fill(m, 0.0), tf * m


def _split_v13(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """观测格式版本 13 新增的特征位置：战斗计数记录 13–19、路线摘要 16–19、能力记录 3（附魔已失效，决策记录 183）（以前这些位置为 0）。返回（清零后的特征，只有这些位置的特征），
    后者走单独的 feat_v13，不进原来的 feat_v11（它的 14–19 列已被招式、玩家生物的特征练过）和 feat_x。"""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (((kind == COMBAT_STAT)[:, None] & (cols >= 13)) | ((kind == ROUTE_SUMMARY)[:, None] & (cols >= 16))
         | ((kind == POWER)[:, None] & (cols == 3)))
    return tf.masked_fill(m, 0.0), tf * m


def _split(f_combat: nn.Module, f_macro: nn.Module, x: torch.Tensor, macro: torch.Tensor, k: int = 0) -> torch.Tensor:
    """按行分给两个头：macro 为真的行用局外决策的头，其余用战斗的头。k 为 0 时头输出一个数（返回 [B]），否则输出 k 个（返回 [B, k]）。"""
    yc, ym = f_combat(x), f_macro(x)
    if not k:
        yc, ym = yc.squeeze(-1), ym.squeeze(-1)
        return torch.where(macro, ym, yc)
    return torch.where(macro[:, None], ym, yc)


def _zero_sum(score: torch.Tensor, cs: torch.Tensor, B: int) -> torch.Tensor:
    """架构 2（ModelConfig.cand_zero_sum）：每一步的有效候选打分减去本步平均（fp32 累加，结果回到 score 的类型）。
    没有主机同步、不按候选数分支（C = 0 时各项都是空的，结果仍为空）；没有候选的步不受影响。"""
    s = score.float()
    cnt = s.new_zeros(B).index_add_(0, cs, torch.ones_like(s)).clamp(min=1.0)
    mean = s.new_zeros(B).index_add_(0, cs, s) / cnt
    return (s - torch.index_select(mean, 0, cs)).to(score.dtype)
# ================================================================================================ 동결 구역 끝


CO_BINS = 41        # 战后血量（占开战时最大生命的比例，0–1）的分桶数
CO_POT_SLOTS = 5    # 药水输出按帧里的先后最多看 5 瓶


class CombatOutcomeHeads(nn.Module):
    """跳过稳赢战斗的结果头（reports/跳过稳赢战斗方案.md）：从开战第一帧的主干全局表示 g 预测
    赢下这场后的战后血量分布（HL-Gauss，CO_BINS 格）与每瓶药水用掉的概率。不属于 PolicyValueNet：单独的参数、单独的优化器，
    读 g 与药水嵌入的 detach 副本，不往主干回传梯度，对策略与价值的学习没有影响。结构与 tools/combat_model.py 的冻结主干模型的两个头相同，
    可以直接用它训好的头作初值（config.co_init）。"""

    def __init__(self, d: int):
        super().__init__()
        self.hp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, CO_BINS))
        self.pot = nn.Sequential(nn.Linear(2 * d + CO_POT_SLOTS, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        edges = torch.linspace(0.0, 1.0, CO_BINS + 1)
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", (edges[:-1] + edges[1:]) / 2, persistent=False)

    def forward(self, g: torch.Tensor, id_emb: nn.Embedding, pot_vid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """g：[B, d]；pot_vid：[B, CO_POT_SLOTS] 药水的词表 ID（0 为没有）。返回血量分布的对数几率 [B, CO_BINS] 与药水的对数几率 [B, CO_POT_SLOTS]。"""
        g = g.detach().float()
        hl = self.hp(g)
        B = g.shape[0]
        pe = id_emb(pot_vid.clamp(min=0)).detach().float()                        # [B, S, d]
        slot = F.one_hot(torch.arange(CO_POT_SLOTS, device=g.device), CO_POT_SLOTS).float().expand(B, -1, -1)
        pl = self.pot(torch.cat([g[:, None, :].expand(-1, CO_POT_SLOTS, -1), pe, slot], -1)).squeeze(-1)
        return hl, pl


def held_potion_ids(o) -> np.ndarray:
    """帧里我方的药水（词表 ID），按帧里的先后，补 0 到 CO_POT_SLOTS 个。"""
    ti = o.tok_ints
    v = ti[(ti[:, 0] == TokenKind.POTION) & (ti[:, 2] == Zone.ALLY), 1][:CO_POT_SLOTS]
    out = np.zeros(CO_POT_SLOTS, np.int64)
    out[:len(v)] = v
    return out


def use_tf32() -> None:
    """Ampere 及以上显卡的矩阵乘用 TF32：实测训练快约 11%，相对误差约 1e-3，对 PPO 的概率比影响可以忽略。
    学习进程另外用 bf16 混合精度（config.learner_bf16），采集进程的推理保持 FP32。"""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def masked_categorical(logits: torch.Tensor) -> torch.distributions.Categorical:
    return torch.distributions.Categorical(logits=logits)


_CA_EAGER = [False]
_CA_EAGER_LOCK = threading.Lock()


# 동결 구역 부속: _install_ca_eager(PolicyValueNet._ca_stack_eager 를 바꿔 끼운다). 주석 외 변경 금지
def _install_ca_eager() -> None:
    """把 PolicyValueNet._ca_stack_eager 换成 torch.compiler.disable 包过的版本（只做一次；CaTail.__init__ 调用，见其说明）。"""
    with _CA_EAGER_LOCK:
        if not _CA_EAGER[0]:
            PolicyValueNet._ca_stack_eager = torch.compiler.disable(PolicyValueNet._ca_stack_eager)
            _CA_EAGER[0] = True


def _risk_head(width, outputs):
    head = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, outputs))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def _floor_indices(x, floor):
    f = torch.as_tensor(floor, device=x.device, dtype=torch.long).expand(x.shape[:-1])
    return f.clamp(0, SURV_BINS - 1).unsqueeze(-1)


def decode_surv_hazard(surv_logits, floor):
    """현재 층 이전은 1인 누적 생존율(0–54층)과 현재 층 사망 확률을 반환한다."""
    h = surv_logits[..., SURV_MILESTONES:-1].float().sigmoid()
    f = _floor_indices(h, floor)
    h = h.masked_fill(torch.arange(h.size(-1), device=h.device) < f, 0)
    return (1 - h).cumprod(-1), F.pad(h, (0, 1)).gather(-1, f).squeeze(-1)


def decode_surv_hazard_expected_floor(surv_logits, floor):
    """사망과 승리를 합친 기대 종료 층, 승리 조건부 기대 클리어 층을 반환한다."""
    h = surv_logits[..., SURV_MILESTONES:-1].float().sigmoid()
    t = torch.arange(h.size(-1), device=h.device, dtype=h.dtype)
    h = h.masked_fill(t < _floor_indices(h, floor), 0)
    s_incl = (1 - h).cumprod(-1)
    s_prev = F.pad(s_incl[..., :-1], (1, 0), value=1.0)
    p_die = s_prev * h
    clear_floor_hat = 49.0 + 5.0 * surv_logits[..., -1].float().sigmoid()
    exp_floor = (p_die * t).sum(-1) + s_incl[..., -1] * clear_floor_hat
    return exp_floor, clear_floor_hat


def decode_surv_softmax_renorm(surv_logits, floor):
    """과거 층을 빼고 클리어 범주를 포함해 다시 정규화한다."""
    x = surv_logits[..., SURV_MILESTONES:].float()
    f = _floor_indices(x, floor)
    p = x.masked_fill(torch.arange(x.size(-1), device=x.device) < f, -torch.inf).softmax(-1)
    return (p.gather(-1, f) * (f < SURV_BINS - 1)).squeeze(-1)


def decode_hp_dist(logits):
    """전투 종료 HP 분포 로짓 → (전투 사망 확률, 생존 조건부 기대 HP, 기대 HP 점수).
    점수는 사망을 −100으로 친 기대값이다. 생존 질량은 1 − p_die와 같지만, p_die가 1에 가까울 때 float32 뺄셈이 유효숫자를 잃으므로 생존 칸을 직접 더한다."""
    probs = logits.float().softmax(-1)
    p_die = probs[..., 0]
    exp_hp_all = (probs * torch.arange(probs.size(-1), device=probs.device, dtype=probs.dtype)).sum(-1)
    exp_hp_surv = exp_hp_all / probs[..., 1:].sum(-1).clamp_min(1e-8)
    return p_die, exp_hp_surv, -100.0 * p_die + exp_hp_all


@torch.no_grad()
def reset_hazard(net):
    net.surv_head[-1].weight[SURV_MILESTONES:].zero_()
    net.surv_head[-1].bias[SURV_MILESTONES:].fill_(-4.6)
    if hasattr(net, "surv_head_m"):
        net.surv_head_m[-1].weight[SURV_MILESTONES:].zero_()
        net.surv_head_m[-1].bias[SURV_MILESTONES:].fill_(-4.6)
