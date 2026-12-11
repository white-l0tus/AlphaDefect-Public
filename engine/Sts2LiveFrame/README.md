# Sts2LiveFrame — 실게임 프레임 키트 (Wave 2)

설계서: `sts2-research/research_notes/fable_simadvisor_direct_frame_design_20261207.md` 4.2, 4.5, 7절 W0-2·W2-1·W2-2.

학습·평가가 쓰는 C# 관측 인코더(`Sts2Headless/Engine/Obs/**`, `Observation.cs`, `Decision.cs`, `Vocab.cs`, `Compat/**`)를
소스 링크로 그대로 컴파일한 클래스 라이브러리다. 후보 열거 규칙(`Engine/DecisionRules.cs`)도 헤드리스와 같은 소스를 링크한다. 게임 프로세스 안(SpireMentor 모드)에서 실제 게임 객체로 정답 프레임을 만든다.

| 파일 | 역할 |
| :--- | :--- |
| `LiveSeams.cs` | 헤드리스 전용 접합부(`RunSession`, `RewardsFlow`, `FakeScreens`, `UiFlows`, `AgentCardSelector`, `PendingCardChoice`, `PendingRewards`, `SelectInfo`)의 실게임 재정의. 인코더가 읽는 멤버만 둔다 |
| `LiveContext.cs` | 모드가 채우는 결정 문맥(`LiveScreen` 11종 + 화면별 입력). 파일 머리말에 화면별 필수 값과 키트 기본값 표 |
| `LiveSession.cs` | 호스트 어댑터: `LiveContext` → `DecisionRules` 입력, 포착 동안만 접합부 채우기, 반복 국면 절단·휴식 진행 추적, 부작용 없는 유물 목록 |
| `LivePatches.cs` | 기록 전용 훅: `Observation.DrawTop` 추적 패치, 전투 승리 카운터, 포션 사용 전후(`AgentCardSelector.UsingPotion`) |
| `PurityProbe.cs` | `I-PURE`: `Capture` 전후 RNG 카운터·카드 번호 발급기·더미 장수·생물 지문 비교 |
| `FrameKit.cs` | 공개 API(`FrameKit.Init` / `FrameKit.Capture`, `KitInfo`, `LiveFrame`, `LiveHandle`, `LiveAuto`, `FrameMeta`) |

## 빌드

```bash
cd engine/Sts2LiveFrame
~/.dotnet9/dotnet build -c Release          # 게임 DLL: ~/.local/share/sls2/game/$(cat ../game_version.txt)
# 다른 위치: -p:Sts2GameDir=/path/to/data_sts2_windows_x86_64
```

산출물 `bin/Release/net9.0/Sts2LiveFrame.dll` 하나만 배포한다(게임 DLL 은 넣지 않는다). 키트 폴더에는
`engine/catalog/vocab.txt`·`aliases.txt`·`no_downside_relics.txt` 를 같이 둔다(`FrameKit.Init(kitDir, …)`; 유물 목록이 없으면 유물 자동 수령을 하지 않는다).

## 헤드리스 대조 (L1-b)

```bash
cd engine/Sts2LiveFrame.Check
~/.dotnet9/dotnet build -c Release
# 골든 테이프 10런(7,871프레임): 전 결정 종류 키트 대 Observation.Build 바이트·후보 대조 + 골든 cs_hash 사슬(약 40초)
~/.dotnet9/dotnet bin/Release/net9.0/Sts2LiveFrame.Check.dll --golden <sts2-research>/experiments/parity/golden/witness.jsonl
# 무작위 런(6캐릭터, 전 결정 종류 + 자동 단계 탐침). 카드 묶음·수정구는 강제 옵션으로 덮는다
~/.dotnet9/dotnet bin/Release/net9.0/Sts2LiveFrame.Check.dll --runs FOOL:4,IRONCLAD:3,SILENT:3,DEFECT:3,REGENT:3,NECROBINDER:3 --god
STS2_FORCE_CRYSTAL_SPHERE=1 ~/.dotnet9/dotnet bin/Release/net9.0/Sts2LiveFrame.Check.dll --runs FOOL:2,NECROBINDER:2 --god --grant SCROLL_BOXES --seed LFBUN
# 헤드리스 동작 불변(골든 cs_hash 사슬, serve 프로토콜, 표준 라이브러리만)
python3 -I golden_cs_hash.py --dll ../Sts2Headless/bin/Release/net9.0/Sts2Headless.dll <witness.jsonl>
```

매 결정에서 키트 프레임과 `Observation.Build` 프레임의 바이트(헤더 12·13·14 제외), 후보·핸들(종류·A·B·Slot·Ref·Key·F0–F2),
전투 UID 유무·행동 키 유일성(C-IN-5), 길이 공식(C-IN-2), CRC, `I-PURE`, `ExpectRoute` 대 경로 요약 토큰을 대조한다. 어긋나면 종료 코드 1.
`--kit-fmt 29` 는 음성 대조(반드시 실패해야 한다). `LiveContext` 는 모드처럼 리플렉션으로 채운다.

## 시간 예산(킬스위치)

`Build + Serialize` 시간(`FrameMeta.EncodeMs`)이 `HardBudgetMs`(기본 50 ms)를 `HardBudgetStreak`(기본 3)회 **연속**으로 넘길 때만 키트를 끈다.
초기 JIT(`WarmupCaptures`, 기본 1)와 결정 종류별 첫 포착(`WarmupPerKind`)은 검사에서 빠지고 연속 횟수를 늘리지도 끊지도 않는다.
단발 초과·소프트 예산(5 ms) 초과는 `FrameMeta.BudgetWarning`(로그 메타 경고)과 `SlowStreak` 로만 남는다.
2026-12-07 G1 실게임에서 32프레임 p50 0.78 ms 뒤 .NET GC 1회 30.8 ms 가 옛 기준(16.6 ms 단발)으로 레인을 영구히 꺼서 완화했다.
`dotnet Sts2LiveFrame.Check.dll --budget-selftest` 가 이 판정(`EncodeBudget`)을 합성 시간 열로 시험한다(G1 시퀀스 재현 포함).

## 결정 종류와 자동 단계

- `Capture(ctx)` 는 `ctx.Screen` 의 결정을 `DecisionRules` 로 열거해 프레임과 후보별 핸들을 낸다. 필수 입력이 없거나 결정 지점이 아니면
  `null`(사유는 `FrameKit.LastError`).
- 학습 호스트가 결정 없이 넘기는 단계(고를 것 없는 선택, 상자 열기, 빈 상자, 하나뿐인 부작용 없는 유물, 보상 화면의 금화·부작용 없는 유물)는
  `LiveFrame.Auto` 로 답한다. 바이트·핸들이 없고 결정 순번도 늘지 않는다. 모드는 모델에 묻지 않고 로컬로 수행한다.
- 반복 국면 절단(`loop_cut`)은 실게임에서도 적용한다(`KitOptions.LoopCut`). 무진행 판정패(`StallTurns`)는 적용하지 않는다.
- 헤더 13(`Steps`)은 키트가 포착한 결정 수다(헤드리스는 실행한 결정 수). 헤더 12·14 는 호스트별 누적 카운터다.
