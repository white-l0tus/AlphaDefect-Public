# refactor_gate — sts2rl core refactor regression gate (Wave 0A)

Wave 0A의 회귀 게이트 도구 모음이다. Wave 1 이후의 `sts2rl` 모듈 분리가 **동작을 비트 단위로 보존**하는지 판정한다.
모든 명령은 `--root <트리>`로 검사 대상 트리를 받는다(기본값: 이 체크아웃). 게이트 도구와 기준선은 이 트리의 것을 쓰고, 검사 대상은 다른 worktree여도 된다.

```text
PY=/home/bluearan/fable_opt_test/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
nice -n 10 $PY tools/refactor_gate/check_all.py --root /tmp/wt_core_w1x [--quick] [--moves moves.json]
```

| 게이트 | 스크립트 | 내용 | 기준선 |
| :--- | :--- | :--- | :--- |
| F0-a | `fingerprints.py` | `model.py` 동결 구역 55개 함수(바이트코드 + AST + 기본값 + 전역 이름 클로저), 상수 36개, `__module__ == "sts2rl.model"` | `baseline/f0.json` |
| F0-b | `fingerprints.py` | `PolicyValueNet` 파라미터·버퍼·state_dict 순서와 `seed=0` 초기값 해시, 34개 설정 격자(prod, all-off, default, 각 bool 스위치, pub_hl 그룹) | `baseline/f0.json` |
| F0-c | `fingerprints.py` | `TrainConfig`/`ModelConfig` 필드 이름·순서·기본값·주석 타입, `to_dict()` JSON 바이트 | `baseline/f0.json` |
| F0-d | `fingerprints.py` | `train`/`model`/`actor` 네임스페이스 전체(facade 완전성: 이름이 남아 있고 같은 객체 정체성으로 해석되는지), 모든 `sts2rl` 모듈의 새 인터프리터 단독 import(순환 import) | `baseline/f0.json` |
| F0-e | `fingerprints.py` | `train`/`model`/`actor`/`config`/`ddp`/`ddp_learner`의 함수 266개 인벤토리. 옮긴 함수는 위치와 무관하게 바이트코드·AST·기본값·전역 클로저가 같아야 한다 | `baseline/f0.json` |
| F6 | `actor_replay.py` | 실제 C# 엔진 응답 녹화(3002프레임, 4 env)를 `_actor_loop`에 동기 재생, 큐 아이템(`gid`/`t_send`/`seconds` 제외)과 요청 전체 digest | `baseline/f6.json` |
| F1/F2/F4 | `replay.py` | 실제 `train.main` CLI 경로(단일 cpu, gloo DDP `cpu,cpu`/`cpu,cpu,cpu`)를 고정 아이템으로 3버전 학습, `latest.pt` 내용 digest + `log.jsonl`(시간 필드 제외) digest. 변형 V-A–V-F | `baseline/f1f2f4.json` |

## 고정 입력(fixture)

대용량 fixture는 git 밖(`$REFACTOR_GATE_CACHE`, 기본 `~/refactor_gate_cache`)에 두고 **내용 digest**만 `baseline/f6.json`에 고정한다.

- `actor_stream_v1.pkl.gz`(약 0.8MB): env 슬롯별 엔진 원시 응답 바이트. 내장 타입만 쓰므로 `sts2rl` 클래스 위치와 무관하다. `actor_replay.py record`로 다시 만들 수 있지만 엔진 타이밍 때문에 내용이 달라지므로, 잃어버리면 기준선(f6, f1f2f4)도 다시 만들어야 한다. `gdrive-sts2:` 백업을 권장한다.
- `train_items_v1.pkl.gz`(약 0.75MB): 기준 트리에서 F6 재생으로 만든 학습 아이템 112개(2546스텝). 아이템 값은 만든 호스트의 CPU 수치에 종속되므로 `baseline/f6.json`에 내용 digest로 고정된 파일 자체를 학습 입력으로 쓴다. `Ragged`는 평범한 필드 dict로 저장하고 검사 대상 트리의 `sts2rl.features.Ragged`로 복원한다. `gid`는 첫 등장 순서 ID(`g0000`…), 시간 필드는 0으로 정규화하므로 `actor_replay.py baseline`이 스트림에서 바이트 단위로 같은 파일을 다시 만든다.

## 결정성 처리

- 학습기는 미니배치 순열 등을 **시드 없는 전역 `np.random`**에서 뽑는다(`TrainConfig.seed`는 torch만 시드). 게이트는 `_seed/sitecustomize.py`로 모든 게이트 프로세스(spawn 자식인 DDP rank, prep 프로세스, fixture actor 포함)의 전역 NumPy/`random` RNG를 0으로 고정한다(`REFACTOR_GATE_NP_SEED`).
- actor 쪽은 `ScriptedEnv`가 대기 중인 모든 요청을 슬롯 순서로 한 번에 답하므로 배치 구성이 시간에 의존하지 않는다. 어떤 슬롯이든 녹화가 끝나면 그 시점에서 결정적으로 멈춘다.
- `log.jsonl`에서 제외하는 키: `time`, `sps`, `t_*`, `*_profile`(`ppo_profile`, `parent_profile`, `prep_profile`), `*_seconds`(`ppg_seconds`), `rank_lag`(대기 초 포함) 등 시간·처리량 필드뿐이다. 손실·통계·health는 모두 비교한다.
- DDP 실행은 `timeout -k 10 <초>`로 감싸고, CLI 진입점은 `if __name__ == "__main__":` 아래에 있다(spawn 자식 재import 대비).

## 호스트 종속성과 `--ref-root`

수치 digest(F0-b 초기값, F6 아이템 값, F1/F2/F4 체크포인트·로그)는 **호스트 CPU에 종속**이다. 2026-12-07 `sts2-builder` Spot 재시작으로 VM이 AMD EPYC 7B12에서 Intel Xeon(Broadwell, 둘 다 AVX2)으로 옮겨지자 행동(요청 digest)은 그대로인데 모든 수치 digest가 바뀌었다(`ATEN_CPU_CAPABILITY`, `MKL_CBWR`만 바꿔도 재현된다).

- 기준선 JSON마다 `host`(CPU 모델·벤더·family/model, ATen ISA, torch/numpy 버전, 관련 환경 변수)와 `key`를 기록한다.
- `check`에서 호스트 키가 다르면 F6·F1/F2/F4는 rc 3으로 멈추고, F0-b는 구조(이름·shape·순서)만 비교한다. F0-a/c/d/e는 정적이라 항상 비교한다.
- 다른 호스트에서는 **같은 호스트 A/B**로 검사한다. 기준 트리(a743fdb + 이 게이트 커밋)를 worktree로 두고 `check_all.py --root <후보> --ref-root <기준 트리>`를 실행하면, 기준 digest를 이 호스트에서 다시 만든 뒤 후보와 비교한다(시간 약 2배). 입력 fixture(스트림, 아이템)는 동일하다.

## F4 변형

| 변형 | 내용 |
| :--- | :--- |
| V-A | FOOL prod 스위치 그대로(Muon + 스케줄 프리 Adam/Muon, EMA, HL 가치 헤드, 전투 보조, future head, 런 분할) |
| V-B | 모든 스위치 off: 일반 Adam, EMA·스케줄 프리·헤드 클립 없음, `ModelConfig` bool 전부 False |
| V-C | `co_heads=True`, `value_hl=False` (`co_heads + value_hl` 조합은 B-1 / Wave 0B 병합 후 추가) |
| V-D | 후보 주의(arch 1/2: `cand_attn`, edge bias, zero sum, `unified_cand`) + action dedup + `async_prep_proc` |
| V-E | v4 A1(XMem, typed stem, 공유 ID 표, survival head + `survival_coef 0.1`, recycle) |
| V-F | macro cross-segment(+ 구간 부트스트랩), public value head + HL(pub_hl 그룹), macro_attend, PPG aux phase |

모든 변형은 `d=64, layers=2`, `batch_steps=256`, `minibatch=64`, `epochs=2`, 3버전, `max_policy_lag=10^6`(고정 아이템을 반복 공급하므로)이다.

## Wave 1 사용법

- 함수를 다른 모듈로 옮기면 F0-e가 qualname으로 자동 탐색한다. 이름이 겹치거나 바뀌면 `--moves moves.json`(`{"sts2rl.train:gae": "sts2rl.ppo_math:gae"}`)을 준다.
- facade(`sts2rl.train` 등)는 기존 이름을 모두 재노출해야 F0-d를 통과한다. 새 이름 추가는 허용(`added`로만 보고)된다.
- 의도된 동작 변경이 있는 웨이브는 기준선을 갱신하는 별도 커밋으로 분리하고, 갱신 전후 digest를 커밋 메시지에 남긴다.
