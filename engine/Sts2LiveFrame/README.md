# Sts2LiveFrame — 실게임 프레임 키트 (Wave 0)

설계서: `sts2-research/research_notes/fable_simadvisor_direct_frame_design_20261207.md` 4.2, 4.5, 7절 W0-2.

학습·평가가 쓰는 C# 관측 인코더(`Sts2Headless/Engine/Obs/**`, `Observation.cs`, `Decision.cs`, `Vocab.cs`, `Compat/**`)를
소스 링크로 그대로 컴파일한 클래스 라이브러리다. 게임 프로세스 안(SpireMentor 모드)에서 실제 게임 객체로 정답 프레임을 만든다.

| 파일 | 역할 |
| :--- | :--- |
| `LiveSeams.cs` | 헤드리스 전용 접합부(`RunSession`, `RunSessionMap`, `RewardsFlow`, `FakeScreens`, `UiFlows`, `AgentCardSelector`, `PendingCardChoice`, `SelectInfo`)의 실게임 재정의. 인코더가 읽는 멤버만 둔다 |
| `LiveRules.cs` | 결정 열거. Wave 0 은 전투 턴만(헤드리스 `RunSession.CombatDecision` 과 같은 후보·순서). Wave 2 에서 공유 `DecisionRules.cs` 로 대체 |
| `LivePatches.cs` | 기록 전용 훅: `Observation.DrawTop` 추적 패치, 전투 승리 카운터 |
| `PurityProbe.cs` | `I-PURE`: `Capture` 전후 RNG 카운터·카드 번호 발급기·더미 장수·생물 지문 비교 |
| `FrameKit.cs` | 공개 API(`FrameKit.Init` / `FrameKit.Capture`, `KitInfo`, `LiveFrame`, `LiveHandle`, `FrameMeta`) |

## 빌드

```bash
cd engine/Sts2LiveFrame
~/.dotnet9/dotnet build -c Release          # 게임 DLL: ~/.local/share/sls2/game/$(cat ../game_version.txt)
# 다른 위치: -p:Sts2GameDir=/path/to/data_sts2_windows_x86_64
```

산출물 `bin/Release/net9.0/Sts2LiveFrame.dll` 하나만 배포한다(게임 DLL 은 넣지 않는다). 키트 폴더에는
`engine/catalog/vocab.txt`·`aliases.txt` 를 같이 둔다(`FrameKit.Init(kitDir, …)`).

## 헤드리스 대조 (L1-b 전투 부분)

```bash
cd engine/Sts2LiveFrame.Check
~/.dotnet9/dotnet build -c Release
~/.dotnet9/dotnet bin/Release/net9.0/Sts2LiveFrame.Check.dll --runs FOOL:3,IRONCLAD:1 --god
```

헤드리스 런의 매 전투 결정에서 키트 프레임과 `Observation.Build` 프레임의 바이트(헤더 12·13·14 제외), 후보·핸들,
UID 유무·유일성, 길이 공식, CRC, `I-PURE` 를 대조한다. 어긋나면 종료 코드 1. `--kit-fmt 29` 는 음성 대조(반드시 실패해야 한다).

## Wave 0 범위와 의도적 차이

- 전투 턴만 포착한다. 카드 선택·보상·지도 등은 `Capture` 가 `null` 을 돌려준다(모드는 현행 경로).
- 반복 국면 절단(`RunSession.LoopCut`)과 무진행 판정패(`StallTurns`)는 적용하지 않는다.
- 헤더 13(`Steps`)은 키트가 포착한 결정 수다(헤드리스는 실행한 결정 수). 헤더 12·14 는 호스트별 누적 카운터다.
