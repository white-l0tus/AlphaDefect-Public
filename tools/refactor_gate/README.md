# refactor_gate — sts2rl core refactor Fast Gate (Wave 0 closeout)

설계서 [`fable_sts2rl_core_refactor_design_20261207.md`](/home/bluearan/sts2/research_notes/fable_sts2rl_core_refactor_design_20261207.md) §6.1 Fast Gate(`F0`–`F7`)의 구현이다. Wave 1 이후의 `sts2rl` 모듈 분리가 **동작을 비트 단위로 보존**하는지 판정한다.
모든 명령은 `--root <트리>`로 검사 대상(후보) 트리를 받는다(기본값: 이 체크아웃). 기준 트리는 `--ref-root`다. 게이트 도구와 기준선은 이 트리의 것을 쓴다.

```text
PY=/home/bluearan/fable_opt_test/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
git worktree add /home/bluearan/wt/ref_base feat/sts2rl-core-w0-close        # 기준 트리(영구 디스크, /tmp 금지)
nice -n 10 $PY tools/refactor_gate/check_all.py --root <후보 트리> --ref-root /home/bluearan/wt/ref_base [--quick] [--moves moves.json]
```

| 게이트 | 스크립트 | 내용 | 기준선 |
| :--- | :--- | :--- | :--- |
| F0-a | `fingerprints.py` | 동결 구역(§4.3 등급 C): 함수 56개(바이트코드 + AST + 기본값 + 전역 이름 해석), 그 함수들이 읽는 상수 36개(값 지문, 읽는 집합 자체도 36개 그대로), 구역 부속 `_install_ca_eager`·`ModelConfig`, `__module__ == "sts2rl.model"` | `baseline/f0.json` |
| F0-b | `fingerprints.py` | `PolicyValueNet` 파라미터·버퍼·state_dict 순서와 `seed=0` 초기값 해시. 격자: run10_v4a 운영 모델(296 텐서 · 8 버퍼 · 297 키), 전부 끔, 기본값, bool 스위치 하나씩(14개 스위치 그룹 포함), pub_hl 그룹 | `baseline/f0.json` |
| F0-c | `fingerprints.py` | `TrainConfig` 323개·`ModelConfig` 52개 필드 이름·순서·기본값·주석 타입, 기본값과 run10_v4a(`from_args --config`)의 `to_dict()` JSON 바이트 | `baseline/f0.json` |
| F0-d | `fingerprints.py` | `train`/`model`/`actor` 이름공간(159·92·110개, 같은 객체 정체성으로 해석), 모든 `sts2rl` 모듈의 새 인터프리터 단독 임포트(순환 임포트) | `baseline/f0.json` |
| F0-e | `fingerprints.py` | `train`/`model`/`actor`/`config`/`ddp`/`ddp_learner` 함수 인벤토리. 옮긴 함수는 위치와 무관하게 바이트코드·AST·기본값·전역 해석이 같아야 한다(자유 이름 닫힘) | `baseline/f0.json` |
| F1 | `replay.py matrix/check` | 실제 `train.main` CLI 경로, 고정 아이템 3버전 × 2에폭, 장치 `cpu`·`cpu,cpu`·`cpu,cpu,cpu`(gloo) × 변형 V-A–V-F. `latest.pt` 내용 지문. `nan_skipped = 0`(V-D만 `> 0`) | `baseline/f1f2f3.json` |
| F2 | `replay.py` | 같은 실행의 `log.jsonl`(시간·처리량 키 제외)과 `config.json`(`run_dir` 제외) 지문 | `baseline/f1f2f3.json` |
| F3 | `replay.py` | **Wave 0: 기준선 포착**. 실제 `main()`이 만든 옵티마이저 전부(클래스, 그룹 → 파라미터 이름), Muon 대상, `opt.no_step_params`, 옵티마이저별로 실제 스텝을 밟은 파라미터(`cpu` 사례). ②부정 대조 5종·③첫 버전 증분 감사는 Wave 1C(`optim_setup.py`)에서 이 스냅숏을 기준으로 붙인다 | `baseline/f1f2f3.json` |
| F4 | `replay.py cross` | 교차 재개: 트리 X로 2버전 → 저장 → 트리 Y로 4버전까지 재개. (ref→ref), (ref→cand), (cand→ref), (cand→cand) 네 지문이 같아야 한다. `cpu`, `cpu,cpu,cpu` | `baseline/f4.json` |
| F5 | `dry_resume.py` | 실제 run10_v4a `*_full.pt`(`gdrive-sts2:fool114/run10_v4a/keep/`의 최신, 캐시 `ckpt/`)를 두 트리에서 `--actors 0 --eval-runs 0 --learner-device cpu --learner-compile false --combat-anchor-coef 0 --async-prep-proc false --total-steps 0`으로 적재 → 0스텝 → 재저장. 두 트리 재저장본 동일, 원본과 `state`·`opt_sf`·`muon`·`ema`·`fh_sd` 비트 동일. `sf_x`는 저장 때 다시 계산하는 쓰기 전용 파생값이라 GPU 원본 대비 1 ulp 이내(아래) | `baseline/f5.json` |
| F6 | `actor_replay.py` | 실제 C# 엔진 응답 녹화(run10_v4a 액터 설정, 4 env)를 `_actor_loop`에 동기 재생, 큐 아이템(`gid`/`t_send`/`seconds` 제외)과 요청 전체 지문 | `baseline/f6.json` |
| F7 | `pytest` | `python/tests` 전체. 실패·건너뜀 목록이 기준선과 같아야 한다(새 실패 0) | `baseline/f7_known_failures.json` |

## F1 설정 변형(§6.1)

모든 변형은 커밋된 `baseline/run10_v4a_config.json`(`experiments/fool114/run10_v4a_config.json`의 바이트 사본, 기준선 JSON에 두 파일의 SHA-256 일치 여부를 기록)에 CPU 축소(`SCALE_TRAIN`: 256스텝 배치, 미니배치 64, 2에폭, 3버전, `learner_compile = False`, `target_kl = 1e9`, `max_policy_lag = 10^6` / `SCALE_MODEL`: `d = 64`, 2층, `xmem_layers = (1,)`)를 얹은 뒤 아래를 덮는다. 나머지(`async_prep_proc`, `collate_workers = 2`, `prefetch_steps = 0.6`, `action_dedup`, `learner_bf16`·`learner_fast`(CPU에서는 `main()`이 끈다) 등)는 운영값 그대로다.

| 변형 | 덮는 것 | 겨냥하는 경로 |
| :---: | :--- | :--- |
| V-A | 없음(운영 축소판) | Muon + SF-Adam + `sf_muon` + EMA + `fh` + `value_hl` + 공개 가치 헤드(HL) + 통합 후보 + 후보 주의 + 관계 편향 + 영합 + XMem + 유형별 스템 + 공유 ID 표 + 생존 헤드 + 관측 v16–v27 + 미래 콘텐츠 |
| V-B | `optimizer = adam`, `sf_adam`·`sf_muon` 끔, `grad_accum = 2`, `weight_decay = 0.01`, `value_warmup_until = 2`, `ppg_every = 2` | 옛 옵티마이저, 누적, 가치만 학습, PPG |
| V-C | `combat_anchor_coef = 0.1`(교사 = 같은 설정의 seed 1 망, `run_dir/teacher.pt`), `co_heads = True`(`value_hl`과 함께: B-1 경로), `shared_id_emb = False`(`main()`이 결과 헤드와 공유 ID 표의 조합을 거부한다) | torch 난수 소비 순서, 교사 방송, `co_inputs` 송수신 |
| V-D | 픽스처 액터가 세 번째로 보내는 아이템의 `rewards[0] = +inf` | 건너뛰기, `neutralize`, `nan_batches` |
| V-E | 모든 런 아이템에 `surv_ragged`(균등 간격 최대 24행), 모든 아이템에 `phi_label`(난수 없음), `phi_coef = 0.1`, `phi_batch = 16` | `surv_update`, `phi_update`, 부가 동기화 |
| V-F | 1단계: `public_value_hl = False`로 1버전 → 2단계: 같은 실행 디렉터리에서 V-A로 3버전까지 재개 | `align_opt_groups`(Adam·SF-Adam), 새 스위치 그룹 |

## 고정 입력(fixture)

대용량 fixture는 git 밖(`$REFACTOR_GATE_CACHE`, 기본 `~/refactor_gate_cache`, 백업 `gdrive-sts2:refactor_gate_cache/`)에 두고 **내용 지문**만 기준선에 고정한다.

- `actor_stream_v2.pkl.gz`: env 슬롯별 엔진 원시 응답 바이트(run10_v4a 액터 설정으로 녹화). 내장 타입만 쓰므로 `sts2rl` 클래스 위치와 무관하다. `actor_replay.py record`로 다시 만들 수 있지만 엔진 타이밍 때문에 내용이 달라지므로, 잃어버리면 기준선(f6, f1f2f3, f4)도 다시 만들어야 한다.
- `train_items_v2.pkl.gz`: 기준 트리에서 F6 재생으로 만든 학습 아이템. 값이 호스트 CPU 수치에 종속되므로 `baseline/f6.json`에 내용 지문으로 고정된 파일 자체를 학습 입력으로 쓴다. `Ragged`는 평범한 필드 dict로 저장하고 검사 대상 트리의 `sts2rl.features.Ragged`로 복원한다.
- `ckpt/v<N>_full.pt`: F5 입력(`dry_resume.py fetch`가 `rclone ls`로 최신 `*_full.pt`를 골라 받는다). 기준선에는 파일 SHA-256을 고정한다.
- `*_v1.pkl.gz`: Wave 0A(옛 운영 설정 `fool_ema_v24181`) 시절 fixture. 기록용으로만 남긴다.

## F5의 `sf_x` 허용 오차

`sf_x`는 재개 때 읽지 않는 내보내기 전용 값이다. 저장할 때 `opt_sf`·`muon`에서 `x = (y − (1 − β1)·z) / β1`로 다시 계산한다. GPU에서 만든 체크포인트를 CPU에서 재저장하면 마지막 비트만 다르다(CUDA가 식을 FMA로 묶는다). `v5200_full.pt`에서는 297개 텐서 가운데 282개가 달랐고, 모든 원소의 차이가 1 ulp 이내였다. 그래서 원본 대비 판정만 `≤ 1 ulp`로 두고, 두 트리 사이의 재저장본은 파일 내용 전체가 비트 동일해야 한다.

## 결정성 처리

- 학습기는 미니배치 순열 등을 **시드 없는 전역 `np.random`**에서 뽑는다(`TrainConfig.seed`는 torch만 시드). 게이트는 `_seed/sitecustomize.py`로 모든 게이트 프로세스(spawn 자식인 DDP rank, prep 프로세스, fixture actor 포함)의 전역 NumPy/`random` RNG를 0으로 고정한다(`REFACTOR_GATE_NP_SEED`). 재개(V-F 2단계, F4 후반)는 새 프로세스라 같은 시드에서 다시 시작한다. 세 트리 조합이 모두 같은 지점에서 재시작하므로 비교가 성립한다.
- actor 쪽은 `ScriptedEnv`가 대기 중인 모든 요청을 슬롯 순서로 한 번에 답하므로 배치 구성이 시간에 의존하지 않는다.
- 지문에서 빼는 것은 `config.run_dir` 하나다(§6.2). V-C 교사 경로처럼 `run_dir` 아래 경로는 `<run_dir>/…`로 정규화한다.
- `log.jsonl`에서 제외하는 키: `time`, `sps`, `t_*`, `*_profile`, `*_seconds`, `rank_lag` 등 시간·처리량 필드뿐이다. 손실·통계·health는 모두 비교한다.
- DDP 실행은 `timeout -k 10 <초>`로 감싸고, CLI 진입점은 `if __name__ == "__main__":` 아래에 있다(spawn 자식 재임포트 대비).

## 호스트 종속성과 `--ref-root`

수치 지문(F0-b 초기값, F6 아이템 값, F1–F4 체크포인트·로그)은 **호스트 CPU에 종속**이다. 2026-12-07 `sts2-builder`는 Spot 재시작마다 CPU가 바뀌었고(AMD EPYC 7B12 → Intel Xeon Broadwell → `c2d-standard-16` AMD EPYC 7B13), 행동(요청 지문)은 그대로인데 수치 지문은 전부 바뀌었다.

- 기준선 JSON마다 `host`(CPU 모델·벤더·family/model, ATen ISA, torch/numpy 버전, 관련 환경 변수)와 `key`를 기록한다. 현재 기준선은 `c2d-standard-16`(AMD EPYC 7B13)에서 만들었다.
- `check`에서 호스트 키가 다르면 F6·F1–F3은 rc 3으로 멈추고, F0-b는 구조(이름·모양·순서)만 비교한다. F0-a/c/d/e는 정적이라 항상 비교한다. F5의 재저장본은 순수 적재·저장 왕복이라 호스트와 무관하게 비교한다.
- 다른 호스트에서는 `check_all.py --root <후보> --ref-root <기준 트리>`로 **같은 호스트 A/B**를 한다. 기준 digest를 이 호스트에서 다시 만든 뒤 후보와 비교한다(시간 약 2배). 입력 fixture(스트림, 아이템, 체크포인트)는 동일하다.

## 기준선 다시 만들기(같은 트리 2회 재현 확인 포함)

```text
$PY tools/refactor_gate/actor_replay.py record                      # fixture 녹화(엔진 필요, 1회)
$PY tools/refactor_gate/fingerprints.py snapshot                    # F0
$PY tools/refactor_gate/actor_replay.py baseline                    # F6 (내부에서 재생 2회 일치 확인) + 학습 아이템 고정
$PY tools/refactor_gate/replay.py matrix --reps 2 --out tools/refactor_gate/baseline/f1f2f3.json   # F1/F2/F3 (rep 2회 일치)
$PY tools/refactor_gate/replay.py cross --out tools/refactor_gate/baseline/f4.json                  # F4 (4조합 일치)
$PY tools/refactor_gate/dry_resume.py fetch && $PY tools/refactor_gate/dry_resume.py run --out tools/refactor_gate/baseline/f5.json
$PY tools/refactor_gate/check_all.py                                # 두 번째 통과: 모든 게이트가 방금 만든 기준선과 같아야 한다
```

## F7(pytest)

저장소 루트에서 다음과 같이 실행한다. 빌더의 가상 환경을 쓰려면 `PY`에 인터프리터 경로를 지정한다. 기본값은 현재 환경의 `python3`이다.

```bash
export PY=/home/bluearan/fable_opt_test/.venv/bin/python
tools/refactor_gate/run_tests.sh unit
tools/refactor_gate/run_tests.sh integration
tools/refactor_gate/run_tests.sh core
tools/refactor_gate/run_tests.sh experimental
tools/refactor_gate/run_tests.sh f7
```

| 모드 | 경로 | 마커 선택식 | 워커 |
| :--- | :--- | :--- | :--- |
| `unit` (Fast Unit) | `tests/unit` | `not slow` | 4 |
| `integration` | `tests/integration` | `not slow and not perf and not experimental` | 6 |
| `core` (Core Full) | `tests` | `not slow and not perf and not experimental` | 6 |
| `experimental` (정기 검사) | `tests` | `experimental or perf` | 6 |
| `f7` (F7 호환) | `tests` | `not slow` | 6 |

실행기는 `python/`에서 pytest를 시작한다. 6워커 모드는 `--dist=worksteal`을 사용한다. 모든 모드에 `nice -n 10`, `ionice -c 2 -n 7`을 적용하고 OMP·MKL·OpenBLAS·Torch·Rayon 스레드를 각각 1개로 제한한다. `STS2_BIN_DIR` 기본값은 `/home/bluearan/sts2/spire-mentor/sts2-rs/target/release`이고 `STS2_RUST_BIN` 기본값은 그 안의 `fool-envd`다. 모드 뒤에 `-q -rs` 같은 pytest 옵션을 붙일 수 있다.

실험 마커는 실엔진을 쓰는 `tests/e2e/test_dread_exit_gate0.py` 전체와 `tests/integration/test_prop5_arm_k.py`의 대조군 1회·추출 64회 반복 학습에 적용한다. 실험만 실행하려면 `tools/refactor_gate/run_tests.sh experimental -m experimental`을 쓴다. K 암 재개 검사는 합성 궤적으로 학습기 저장·복원을 검증하므로 Core에 포함한다. 통계·판정·표본 추출 수학과 기본 설정은 단위 검사에 유지한다.

공용 헬퍼는 `tests/support`에서 가져온다. 테스트 경로와 계층 마커가 일치하지 않거나 계층 마커가 여러 개면 수집 단계에서 실패한다. `baseline/f7_known_failures.json`에 경로 변경과 건너뜀 건수를 기록한다. 허용된 실패와 불안정 예외는 없다.

엔진 의존 테스트는 `STS2_HEADLESS_DLL`, `STS2_BIN_DIR`, `STS2_RUST_BIN`을 지정하고, worktree에는 `engine/Sts2Headless/bin` 심볼릭 링크와 `<worktree 부모>/experiments → /home/bluearan/sts2/experiments` 링크를 둔다(`test_actor_cg.py`가 `experiments/advisor`를 찾는다).

## Wave 1 사용법

- 함수를 다른 모듈로 옮기면 F0-e가 qualname으로 자동 탐색한다. 이름이 겹치거나 바뀌면 `--moves moves.json`(`{"sts2rl.train:gae": "sts2rl.ppo_math:gae"}`)을 준다.
- facade(`sts2rl.train` 등)는 기존 이름을 모두 재노출해야 F0-d를 통과한다. 새 이름 추가는 허용(`added`로만 보고)된다.
- `UNK_ID`를 `model_state.py`로 옮겨도 동결 함수가 읽는 값은 F0-a 상수 지문으로 고정된다.
- 의도된 동작 변경이 있는 웨이브는 기준선을 갱신하는 별도 커밋으로 분리하고, 갱신 전후 digest를 커밋 메시지에 남긴다.
- **의도된 함수 본문 변경(이동이 아닌 것)**: 설계서 5.2절이 허용한 편집(`train.main`의 M3 교체와 한 줄짜리 7곳, `ddp.py`의 공유 메모리 임포트 위치)은 `f0.json`을 다시 찍지 않고 `baseline/expected_changes.json`에 그 함수의 **새 지문 전체**(바이트코드·AST·기본값·전역 해석)를 고정한다. `fingerprints.py expect --key <mod:qualname> --reason "…"`가 현재 트리에서 기록하고, 바뀐 필드와 전역 해석 차이(`globals_diff`)를 남긴다. F0-e는 그 함수가 기준선과 같거나 고정한 지문과 정확히 같을 때만 통과(`expected_changed`)시키고, 그 뒤 한 글자라도 더 바뀌면 다시 실패한다.
