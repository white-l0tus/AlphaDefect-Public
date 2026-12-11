// FrameKit 공개 API (설계서 4.2.1).
//
// 모드가 쓰는 표면은 FrameKit.Init / FrameKit.Capture 와 아래 자료형뿐이다. 키트는 Godot 화면 노드를 직접 만지지 않고
// 게임 모델 객체만 읽는다(같은 키트를 헤드리스 안에서도 돌려 대조할 수 있게, 설계서 6.2 L1-b).
//
// 모드 본체는 여러 게임 빌드에 한 DLL 로 바인딩하므로 이 어셈블리를 컴파일 참조하지 않는다. 실행 중인 게임이 키트의 대상 빌드와 맞을 때만
// 리플렉션으로 적재해 Init/Capture 를 부른다(spire-mentor-mod/FrameLane.cs). 그래서 공개 표면은 BCL 타입과 이 파일의 타입만 쓴다.

using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using Sts2Headless;

namespace Sts2LiveFrame;

/// <summary>Init 옵션. 값은 모델 매니페스트(설계서 4.3.3)와 모드 설정에서 온다.</summary>
public sealed class KitOptions
{
    /// <summary>실행 중인 게임 빌드("v0.114.0" 형식, 모드의 SimGameVersion). null 이면 확인하지 않고 진행하되 KitInfo.Notes 에 남긴다.</summary>
    public string? RunningGameVersion { get; init; }
    /// <summary>관측 포맷 고정(매니페스트의 obs_format). null 이면 캐릭터별 기본(Observation.FormatFor; 풀 = 27).</summary>
    public int? ObsFormat { get; init; }
    /// <summary>I-PURE 순수성 검사(그림자·디버그 모드에서 켠다).</summary>
    public bool PurityCheck { get; init; } = true;
    /// <summary>경고만 남기는 인코딩 시간(ms). 설계서 4.2.5 의 p99 목표. 넘으면 FrameMeta.BudgetWarning 에 기록한다.</summary>
    public double SoftBudgetMs { get; init; } = 5.0;
    /// <summary>
    /// 차단 기준 인코딩 시간(ms). 이 값을 <see cref="HardBudgetStreak"/> 회 연속으로 넘길 때만 키트를 끈다. 0 이하면 끄지 않는다.
    /// G1 실게임(2026-12-07): 32프레임 p50 0.78 ms 뒤 .NET GC 1회 30.8 ms 로 16.6 ms 단발 기준이 레인을 영구히 껐다 → 50 ms × 연속 3회로 완화.
    /// 단발 초과는 FrameMeta.BudgetWarning(로그 메타 경고)로만 남긴다.
    /// </summary>
    public double HardBudgetMs { get; init; } = 50.0;
    /// <summary>차단에 필요한 연속 초과 횟수(1 이면 단발 차단).</summary>
    public int HardBudgetStreak { get; init; } = 3;
    /// <summary>예산 검사에서 빼는 첫 포착 수(초기 JIT 예열).</summary>
    public int WarmupCaptures { get; init; } = 1;
    /// <summary>결정 종류마다 첫 포착도 예산 검사에서 뺀다(종류마다 인코더 경로가 처음 JIT 된다). 빠진 포착은 연속 횟수를 늘리지도 끊지도 않는다.</summary>
    public bool WarmupPerKind { get; init; } = true;
    /// <summary>반복 국면 절단(학습 호스트의 loop_cut, 설계서 4.2.3: 실게임에서도 그대로 적용).</summary>
    public bool LoopCut { get; init; } = true;
    /// <summary>보상 화면의 금화를 결정 대신 Auto(TakeReward)로 답한다(학습 호스트 기본).</summary>
    public bool AutoGold { get; init; } = true;
    /// <summary>부작용 없는 유물(키트 폴더 no_downside_relics.txt)을 보상 화면·보물 방에서 Auto 로 답한다(학습 호스트 기본).</summary>
    public bool AutoRelics { get; init; } = true;
    /// <summary>키트 Harmony 인스턴스 ID(모드의 패치와 분리).</summary>
    public string HarmonyId { get; init; } = "sts2liveframe";
}

/// <summary>Init 결과. 와이어의 frame.kit 과 모델 매니페스트 대조(C-IN-1)에 쓰인다.</summary>
public sealed class KitInfo
{
    public bool Ok { get; internal set; }
    /// <summary>Ok = false 일 때 사유(사람이 읽는 한 줄).</summary>
    public string? Why { get; internal set; }
    /// <summary>키트가 컴파일된 게임 빌드(engine/game_version.txt).</summary>
    public string Game { get; internal set; } = "";
    public string? RunningGame { get; internal set; }
    /// <summary>실행 중 빌드가 같은 vX.Y 의 다른 핫픽스(사용자 결정 9.3-6: GameCompat 을 통과하면 계속 사용).</summary>
    public bool Hotfix { get; internal set; }
    /// <summary>인코더 소스 리비전(빌드 때 git 단축 해시, 없으면 빈 문자열).</summary>
    public string EncoderRev { get; internal set; } = "";
    /// <summary>고정한 관측 포맷. null 이면 캐릭터별 기본(프레임 헤더 0 에 실제 값).</summary>
    public int? ObsFormat { get; internal set; }
    public int TokFeats { get; internal set; }
    public int CandFeats { get; internal set; }
    public int HeaderInts { get; internal set; }
    public int VocabN { get; internal set; }
    /// <summary>vocab.txt 바이트의 SHA-256(소문자 16진).</summary>
    public string VocabSha { get; internal set; } = "";
    public bool RouteSummary { get; internal set; }
    public bool Privileged { get; internal set; }
    /// <summary>GameCompat 에 등록된 리플렉션·패치 대상 수와 못 찾은 것("缺 ..." 줄).</summary>
    public int CompatNeeds { get; internal set; }
    public IReadOnlyList<string> CompatMissing { get; internal set; } = Array.Empty<string>();
    public IReadOnlyList<string> Notes { get; internal set; } = Array.Empty<string>();
    public double InitMs { get; internal set; }
    /// <summary>no_downside_relics.txt 항목 수(없으면 0: 유물 자동 수령 없음).</summary>
    public int NoDownsideN { get; internal set; }
    public bool LoopCut { get; internal set; }
    /// <summary>포착하는 결정 종류(LiveScreen 이름).</summary>
    public IReadOnlyList<string> Screens { get; internal set; } = Array.Empty<string>();
}

/// <summary>후보 하나의 실게임 핸들. 후보 순서와 같은 순서·같은 길이.</summary>
public sealed class LiveHandle
{
    /// <summary>후보 번호 = 응답의 best.cand.</summary>
    public int Index { get; internal init; }
    /// <summary>ActionKind 값(EndTurn 1, PlayCard 2, UsePotion 3 ...; 와이어 handles[i].k). 종류별 필드는 아래 표.</summary>
    public int Kind { get; internal init; }
    /// <summary>실제 객체 참조(카드, 포션, 보상, 이벤트 선택지, 휴식 선택지, 지도 노드, 유물 ...). 모드가 실행·HUD 인덱스 계산에 쓴다.</summary>
    public object? A { get; internal init; }
    /// <summary>대상 생물(전투), 강화 미리보기 사본(강화 선택), 마우스를 올리면 보이는 카드·유물·포션(이벤트). 없으면 null.</summary>
    public object? B { get; internal init; }
    /// <summary>
    /// 화면 위치(없으면 null): SelectCard = LiveContext.SelectOptions 인덱스, PickCardReward = RewardCards 인덱스,
    /// CardRewardAlt = RewardCards.Count + RewardAlternatives 인덱스, PickBundle = 묶음 인덱스, EventOption = CurrentOptions 인덱스,
    /// RestOption = 휴식 선택지 인덱스, PickRelic = 보물 유물 인덱스, DiscardPotion = 포션 벨트 슬롯.
    /// </summary>
    public int? Slot { get; internal init; }
    /// <summary>실행용 객체: Buy = MerchantEntry(A 는 그 안의 카드·유물·포션, 제거 서비스는 A = Ref), MinigameCell = 수정구 칸.</summary>
    public object? Ref { get; internal init; }
    /// <summary>CardRewardAlt 의 어휘 키(대체 선택지 OptionId 에서 유도).</summary>
    public string? Key { get; internal init; }
    /// <summary>Buy: F0 = 가격. PickBundle: F0 = 묶음 인덱스. MinigameCell: F0 = x, F1 = y, F2 = 도구(0 작은, 1 큰).</summary>
    public float F0 { get; internal init; }
    public float F1 { get; internal init; }
    public float F2 { get; internal init; }
    /// <summary>전투 카드 번호(NetCombatCardDb). 손패 카드 후보만.</summary>
    public uint? CardUid { get; internal init; }
    /// <summary>대상 생물 번호(Creature.CombatId).</summary>
    public uint? TargetUid { get; internal init; }
    /// <summary>포션 벨트 슬롯(Player.PotionSlots 의 인덱스).</summary>
    public int? PotionSlot { get; internal init; }
}

/// <summary>포착 부가 정보(와이어 frame.* 와 그림자 기록).</summary>
public sealed class FrameMeta
{
    public int Format { get; internal init; }
    /// <summary>전투 밖 프레임이 경로 요약 토큰을 싣고 있다(와이어 frame.expect_route; 전투 프레임은 항상 거짓).</summary>
    public bool ExpectRoute { get; internal init; }
    /// <summary>"full" / "partial" / "none".</summary>
    public string DrawTop { get; internal init; } = "none";
    public double EncodeMs { get; internal init; }
    /// <summary>I-PURE 를 돌렸는지와 결과.</summary>
    public bool PurityChecked { get; internal init; }
    public bool PurityOk { get; internal init; } = true;
    public IReadOnlyList<string> PurityDiffs { get; internal init; } = Array.Empty<string>();
    /// <summary>바이트의 CRC-32(IEEE). 와이어 frame.crc32.</summary>
    public uint Crc32 { get; internal init; }
    public int? CombatUid { get; internal init; }
    public int Round { get; internal init; }
    public int Turn { get; internal init; }
    /// <summary>헤더 14: 어휘 밖 키 누적 수(C-IN-6).</summary>
    public int VocabMissing { get; internal init; }
    /// <summary>이번 런에서 키트가 포착한 결정 순번(헤더 13).</summary>
    public int Step { get; internal init; }
    /// <summary>결정 종류(LiveScreen 이름).</summary>
    public string Screen { get; internal init; } = "";
    /// <summary>후보 열거(DecisionRules) 시간(ms). EncodeMs 에는 들어가지 않는다.</summary>
    public double RulesMs { get; internal init; }
    /// <summary>예산 경고(소프트 초과, 또는 차단 기준 단발 초과 "n/3"). 없으면 null. 모드는 그대로 로그 메타에 남긴다.</summary>
    public string? BudgetWarning { get; internal init; }
    /// <summary>차단 기준(HardBudgetMs) 연속 초과 횟수(이 포착 포함).</summary>
    public int SlowStreak { get; internal init; }
    /// <summary>이 포착이 예산 검사에서 빠졌는가(초기 JIT, 결정 종류별 첫 포착).</summary>
    public bool BudgetExempt { get; internal init; }
}

/// <summary>
/// 결정 없이 모드가 로컬로 수행할 단계(설계서 4.2.3: 학습 호스트의 자동 단계). 프레임·후보가 없고 결정 순번도 늘지 않는다.
/// </summary>
public sealed class LiveAuto
{
    /// <summary>
    /// "SubmitSelection": 고를 것이 없는 선택 — SelectOptions 앞에서부터 Count 장을 골라 확인한다(Count 0 이면 빈 확인).
    /// "OpenChest": 보물 상자를 연다. "EmptyChest": 빈 상자 — 진행한다.
    /// "TakeRelic": 보물 유물이 하나뿐이고 부작용이 없다 — Slot 의 유물(Target)을 집는다.
    /// "TakeReward": 보상 화면에서 Target(금화 또는 부작용 없는 유물 보상)을 받는다.
    /// </summary>
    public string Kind { get; internal init; } = "";
    public int Count { get; internal init; }
    public int? Slot { get; internal init; }
    public object? Target { get; internal init; }
}

/// <summary>한 결정의 정답 프레임.</summary>
public sealed class LiveFrame
{
    /// <summary>Observation.Serialize() 그대로(라벨 길이 0).</summary>
    public byte[] Bytes { get; internal init; } = Array.Empty<byte>();
    /// <summary>DecisionKind 값.</summary>
    public int Kind { get; internal init; }
    public int NumTokens { get; internal init; }
    public int NumCands { get; internal init; }
    public IReadOnlyList<LiveHandle> Handles { get; internal init; } = Array.Empty<LiveHandle>();
    /// <summary>표시 문자열(게임의 현지화 이름). Rust 는 해석하지 않는다.</summary>
    public IReadOnlyList<string> Labels { get; internal init; } = Array.Empty<string>();
    public FrameMeta Meta { get; internal init; } = new();
    /// <summary>
    /// null 이 아니면 결정이 아니라 자동 단계다: Bytes 는 비어 있고 Handles 도 없다. 모드는 모델에 묻지 않고 이 조작을 로컬로 수행한다.
    /// </summary>
    public LiveAuto? Auto { get; internal init; }
}

public static class FrameKit
{
    static readonly object Gate = new();
    static KitInfo? _info;
    static KitOptions _options = new();
    static bool _ready;
    static int _mainThread = -1;
    static int _captures;
    static EncodeBudget _budget = new(new KitOptions());

    /// <summary>Init 결과(아직 안 불렀으면 null).</summary>
    public static KitInfo? Info => _info;
    /// <summary>Capture 가 프레임을 낼 수 있는 상태인지.</summary>
    public static bool Ready => _ready;
    /// <summary>키트가 꺼진 사유(켜져 있으면 null).</summary>
    public static string? DisabledReason { get; private set; }
    /// <summary>마지막 Capture 실패 사유(예외 등, 키트는 켜진 채로 남는 것).</summary>
    public static string? LastError { get; private set; }

    /// <summary>
    /// 어휘 적재, 관측 플래그 고정(RouteSummary = true, Privileged = false), 관측용 패치 설치, GameCompat 자가 진단.
    /// 메인 스레드에서, 게임 콘텐츠(ModelDb)가 적재된 뒤 부른다. 실패하면 Ok = false 와 사유를 돌려주고 키트는 꺼진 채로 남는다.
    /// 두 번째 호출부터는 첫 결과를 그대로 돌려준다.
    /// </summary>
    public static KitInfo Init(string kitDir, KitOptions? options = null)
    {
        lock (Gate)
        {
            if (_info != null) return _info;
            var sw = Stopwatch.StartNew();
            _options = options ?? new KitOptions();
            var info = new KitInfo
            {
                Game = Meta("Sts2GameVersion"),
                EncoderRev = Meta("EncoderRev"),
                RunningGame = _options.RunningGameVersion,
                ObsFormat = _options.ObsFormat,
                TokFeats = TokFeatsFor(_options.ObsFormat),
                CandFeats = CandFeatsFor(_options.ObsFormat),
                HeaderInts = Observation.HeaderInts,
            };
            var notes = new List<string>();
            _info = info;
            try
            {
                // 1. 게임 빌드(사용자 결정 9.3-6: 같은 vX.Y 의 핫픽스는 GameCompat 을 통과하면 계속 사용)
                if (info.RunningGame == null) notes.Add("running game version unknown (not checked)");
                else if (info.RunningGame != info.Game)
                {
                    if (MinorOf(info.RunningGame) is { } rm && rm == MinorOf(info.Game)) { info.Hotfix = true; notes.Add($"hotfix: kit {info.Game}, game {info.RunningGame}"); }
                    else return Fail(info, $"game build {info.RunningGame} != kit build {info.Game}", sw, notes);
                }

                // 2. 어휘(키트 폴더의 vocab.txt, 같은 폴더의 aliases.txt 는 Vocab.Load 가 함께 읽는다)
                string vocabPath = Path.Combine(kitDir, "vocab.txt");
                if (!File.Exists(vocabPath)) return Fail(info, $"vocab.txt not found in {kitDir}", sw, notes);
                Vocab.Load(vocabPath);
                info.VocabN = Vocab.Count;
                info.VocabSha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(vocabPath))).ToLowerInvariant();
                if (Vocab.Count <= 2) return Fail(info, "vocab.txt is empty", sw, notes);
                // 부작용 없는 유물 목록(학습 호스트의 자동 수령, engine/catalog/no_downside_relics.txt). 없으면 유물 자동 수령을 하지 않는다.
                if (!KitData.LoadNoDownside(Path.Combine(kitDir, "no_downside_relics.txt")) && _options.AutoRelics)
                    notes.Add("no_downside_relics.txt not found: relic rewards are never auto-taken");
                info.NoDownsideN = KitData.NoDownsideCount;
                info.LoopCut = _options.LoopCut;
                info.Screens = Enum.GetNames<LiveScreen>();

                // 3. 관측 플래그 고정(설계서 P-6: 실게임은 기본값을 쓰지 않는다)
                Observation.RouteSummary = true;
                Observation.Privileged = false;
                Observation.FutureContent = false;
                Observation.Oracle = false;
                Observation.FormatOverride = _options.ObsFormat;
                Observation.Stage = 0; Observation.BossPrev = 0; Observation.BossNext = 0;
                info.RouteSummary = Observation.RouteSummary;
                info.Privileged = Observation.Privileged;

                // 4. 패치 설치 + 리플렉션 등록(자가 진단 모드: 못 찾은 대상은 던지지 않고 기록)
                GameCompat.SelfCheck = true;
                try
                {
                    LivePatches.Install(_options.HarmonyId);
                    foreach (var t in typeof(FrameKit).Assembly.GetTypes())
                    {
                        if (t.Namespace is not ("Sts2Headless" or "Sts2LiveFrame") || t.IsGenericTypeDefinition || t.Name.StartsWith('<')) continue;
                        try { RuntimeHelpers.RunClassConstructor(t.TypeHandle); }
                        catch (Exception e) { notes.Add($"static init {t.FullName}: {e.GetBaseException().Message}"); return Fail(info, $"static initializer failed: {t.FullName}", sw, notes); }
                    }
                    GameCompat.CardNames("Defect orb channel table (Observation.OrbChannelCards)", Observation.OrbChannelCards);
                }
                finally { GameCompat.SelfCheck = false; }
                var missing = GameCompat.Report().Where(s => s.StartsWith("缺")).ToList();
                info.CompatNeeds = GameCompat.Needs.Count;
                info.CompatMissing = missing;
                if (missing.Count > 0) return Fail(info, $"GameCompat: {missing.Count} required game member(s) missing", sw, notes);

                _budget = new EncodeBudget(_options);
                _mainThread = Environment.CurrentManagedThreadId;
                _ready = true;
                info.Ok = true;
                info.Notes = notes;
                info.InitMs = sw.Elapsed.TotalMilliseconds;
                return info;
            }
            catch (Exception e)
            {
                return Fail(info, "init threw: " + e.GetBaseException().Message, sw, notes);
            }
        }
    }

    /// <summary>
    /// 메인 스레드, 정착 지점에서만 호출. 결정 열거(DecisionRules) → 인코딩 → 핸들 생성.
    /// 키트가 꺼져 있거나, 결정 지점이 아니거나(전투가 출패 단계가 아님 등), 문맥에 필수 값이 없으면 null(사유는 LastError; 모드는 현행 경로로 보낸다).
    /// 학습 호스트가 결정 없이 넘기는 단계면 Auto 가 채워진 프레임(바이트·핸들 없음)을 돌려준다.
    /// </summary>
    public static LiveFrame? Capture(LiveContext context)
    {
        if (!_ready) return null;
        if (Environment.CurrentManagedThreadId != _mainThread) { LastError = "Capture called off the main thread"; return null; }
        context ??= LiveContext.Combat;
        try
        {
            var s = RunSession.State;
            if (s == null || s.Players.Count != 1) return null;     // 매니페스트 범위: 1인 런
            var me = s.Players[0];
            var session = LiveSession.For(s);

            PurityProbe.Snapshot? before = _options.PurityCheck ? PurityProbe.Take(s, me) : null;
            var swRules = Stopwatch.StartNew();
            var plan = session.Decide(context, s, me, _options);
            swRules.Stop();
            if (plan.Auto is { } auto)
                return new LiveFrame
                {
                    Kind = (int)ScreenKind(plan.Screen),
                    Auto = new LiveAuto { Kind = auto.Kind.ToString(), Count = auto.Count, Slot = auto.Slot >= 0 ? auto.Slot : null, Target = auto.Target },
                    Meta = new FrameMeta { Screen = plan.Screen.ToString(), RulesMs = swRules.Elapsed.TotalMilliseconds, Step = session.Run.Steps },
                };
            if (plan.Decision is not { } d)
            {
                if (plan.Why != null) LastError = plan.Why;
                return null;
            }

            var sw = Stopwatch.StartNew();
            Observation obs;
            byte[] bytes;
            session.ApplySeams(plan);
            try
            {
                obs = Observation.Build(session.Run, d, labels: false);
                bytes = obs.Serialize();
            }
            finally { LiveSession.ClearSeams(); }
            sw.Stop();
            List<string> diffs = before != null ? PurityProbe.Diff(before, PurityProbe.Take(s, me)) : new();
            double ms = sw.Elapsed.TotalMilliseconds;
            session.Run.Steps++;
            _captures++;

            var handles = new List<LiveHandle>(d.Choices.Count);
            var labels = new List<string>(d.Choices.Count);
            for (int i = 0; i < d.Choices.Count; i++)
            {
                var ch = d.Choices[i];
                handles.Add(new LiveHandle
                {
                    Index = i, Kind = (int)ch.Kind, A = ch.A, B = ch.B,
                    CardUid = ch.A is CardModel c ? CardUid(c) : null,
                    TargetUid = (ch.B as Creature)?.CombatId,
                    PotionSlot = ch.A is PotionModel p ? IndexOfRef(me.PotionSlots, p) : null,
                    Slot = ch.Slot >= 0 ? ch.Slot : null, Ref = ch.Ref, Key = ch.Key, F0 = ch.F0, F1 = ch.F1, F2 = ch.F2,
                });
                labels.Add(Label(ch));
            }

            // 시간 예산(설계서 4.2.5, G1 피드백): 단발 초과는 경고만, 차단 기준 연속 초과 HardBudgetStreak 회에서만 끈다.
            var (exempt, warn, slowKill) = _budget.Observe(ms, (int)d.Kind);

            var cm = CombatManager.Instance;
            bool inCombat = cm.IsInProgress && me.PlayerCombatState != null;
            var frame = new LiveFrame
            {
                Bytes = bytes, Kind = (int)d.Kind, NumTokens = obs.NumTokens, NumCands = obs.NumCands,
                Handles = handles, Labels = labels,
                Meta = new FrameMeta
                {
                    Format = obs.Header[0], ExpectRoute = !inCombat && HasRouteSummary(obs),
                    DrawTop = LivePatches.DrawTopState(), EncodeMs = ms,
                    PurityChecked = before != null, PurityOk = diffs.Count == 0, PurityDiffs = diffs,
                    Crc32 = Crc32.Compute(bytes), CombatUid = cm.CurrentCombatId?.Value,
                    Round = me.Creature.CombatState?.RoundNumber ?? 0, Turn = me.PlayerCombatState?.TurnNumber ?? 0,
                    VocabMissing = obs.Header[14], Step = session.Run.Steps,
                    Screen = plan.Screen.ToString(), RulesMs = swRules.Elapsed.TotalMilliseconds,
                    BudgetWarning = warn, SlowStreak = _budget.Streak, BudgetExempt = exempt,
                },
            };

            // 꺼짐 조건(설계서 4.2.5). 프레임은 그대로 돌려줘 모드가 사유와 함께 기록하게 한다.
            if (diffs.Count > 0) Disable("I-PURE violation: " + string.Join(", ", diffs));
            else if (slowKill)
                Disable($"encode > hard budget {_options.HardBudgetMs} ms for {_budget.Streak} consecutive captures (last {ms:0.0} ms)");
            return frame;
        }
        catch (Exception e)
        {
            LastError = "capture threw: " + e.GetBaseException().GetType().Name + ": " + e.GetBaseException().Message;
            return null;
        }
    }

    /// <summary>
    /// 프레임에 경로 요약 토큰(TokenKind.RouteSummary)이 있는가. 전투 밖 프레임은 인코더가 RouteSummary 플래그로 갈 수 있는 노드의
    /// 경로 요약을 붙이지만, 막 끝난 막의 보스 보상·막 전환 이벤트처럼 앞으로 갈 노드가 없으면 토큰이 없다. ExpectRoute 는 그래서
    /// "이 프레임이 경로 요약을 싣고 있다"는 뜻이다(플래그 자체가 꺼진 키트는 KitInfo.RouteSummary 핸드셰이크가 잡는다).
    /// </summary>
    static bool HasRouteSummary(Observation obs)
    {
        for (int k = 0; k < obs.TI.Count; k += Observation.TokInts)
            if (obs.TI[k] == (int)TokenKind.RouteSummary) return true;
        return false;
    }

    static DecisionKind ScreenKind(LiveScreen screen) => screen switch
    {
        LiveScreen.Combat => DecisionKind.Combat,
        LiveScreen.CardSelect => DecisionKind.CardSelect,
        LiveScreen.CardReward => DecisionKind.CardReward,
        LiveScreen.Bundle => DecisionKind.Bundle,
        LiveScreen.Rewards => DecisionKind.Rewards,
        LiveScreen.CrystalSphere => DecisionKind.Minigame,
        LiveScreen.Event => DecisionKind.Event,
        LiveScreen.Rest => DecisionKind.RestSite,
        LiveScreen.Shop => DecisionKind.Shop,
        LiveScreen.Treasure => DecisionKind.Treasure,
        LiveScreen.Map => DecisionKind.Map,
        _ => DecisionKind.Stuck,
    };

    /// <summary>키트를 끄고 패치를 걷는다. 이후 Capture 는 null. 모드는 현행 경로로 돌아간다.</summary>
    public static void Disable(string reason)
    {
        lock (Gate)
        {
            if (!_ready && DisabledReason != null) return;
            _ready = false;
            DisabledReason = reason;
            LivePatches.Uninstall();
        }
    }

    static KitInfo Fail(KitInfo info, string why, Stopwatch sw, List<string> notes)
    {
        info.Ok = false;
        info.Why = why;
        info.Notes = notes;
        info.InitMs = sw.Elapsed.TotalMilliseconds;
        DisabledReason = why;
        _ready = false;
        LivePatches.Uninstall();
        return info;
    }

    static string Meta(string key) =>
        typeof(FrameKit).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>().FirstOrDefault(a => a.Key == key)?.Value ?? "";

    /// <summary>"v0.114.1" → "v0.114".</summary>
    static string? MinorOf(string v)
    {
        var parts = v.Split('.');
        return parts.Length >= 2 ? parts[0] + "." + parts[1] : null;
    }

    static int TokFeatsFor(int? fmt) => fmt switch { >= 29 => Observation.TokFeats29, 27 or 28 => Observation.TokFeats27, null => 0, _ => Observation.TokFeats };
    static int CandFeatsFor(int? fmt) => fmt switch { >= 29 => Observation.CandFeats29, >= 26 => Observation.CandFeats26, null => 0, _ => Observation.CandFeats };

    static uint? CardUid(CardModel c)
    {
        try { return NetCombatCardDb.Instance.TryGetCardId(c, out uint id) ? id : null; }
        catch { return null; }      // 정본(불변) 카드는 TryGetCardId 가 던진다
    }

    static int? IndexOfRef<T>(IReadOnlyList<T?> xs, T x) where T : class
    {
        for (int i = 0; i < xs.Count; i++) if (ReferenceEquals(xs[i], x)) return i;
        return null;
    }

    static string Label(Choice ch)
    {
        try
        {
            string a = ch.A switch
            {
                CardModel c => c.Title,
                PotionModel p => p.Title.GetFormattedText(),
                _ => ch.Kind == ActionKind.EndTurn ? "End turn" : ch.Label,
            };
            return ch.B is Creature t ? $"{a} -> {(t.IsPlayer ? "self" : t.Name)}" : a;
        }
        catch { return ch.Label; }
    }
}

/// <summary>
/// 인코딩 시간 예산 판정(설계서 4.2.5, 2026-12-07 G1 피드백). 초기 JIT(WarmupCaptures)와 결정 종류별 첫 포착은 검사에서 빠지고
/// (연속 횟수를 늘리지도 끊지도 않는다), 단발 초과는 경고만 남기며, HardBudgetMs 를 HardBudgetStreak 회 연속으로 넘길 때만 끄라고 답한다.
/// </summary>
internal sealed class EncodeBudget(KitOptions o)
{
    int _captures;
    readonly HashSet<int> _seenKinds = new();

    /// <summary>차단 기준 연속 초과 횟수(마지막 Observe 포함).</summary>
    internal int Streak { get; private set; }

    internal (bool exempt, string? warning, bool kill) Observe(double ms, int kind)
    {
        _captures++;
        bool firstOfKind = _seenKinds.Add(kind);
        bool exempt = _captures <= o.WarmupCaptures || (o.WarmupPerKind && firstOfKind);
        if (exempt) return (true, ms > o.SoftBudgetMs ? $"encode {ms:0.0} ms (warm-up, exempt)" : null, false);
        if (o.HardBudgetMs > 0 && ms > o.HardBudgetMs)
        {
            Streak++;
            int need = Math.Max(1, o.HardBudgetStreak);
            return (false, $"encode {ms:0.0} ms > hard budget {o.HardBudgetMs} ms ({Streak}/{need} consecutive)", Streak >= need);
        }
        Streak = 0;
        return (false, ms > o.SoftBudgetMs ? $"encode {ms:0.0} ms > soft budget {o.SoftBudgetMs} ms" : null, false);
    }
}

/// <summary>CRC-32(IEEE 802.3, zlib 과 같은 값). System.IO.Hashing 패키지 없이 쓰려고 직접 둔다.</summary>
internal static class Crc32
{
    static readonly uint[] Table = Build();

    static uint[] Build()
    {
        var t = new uint[256];
        for (uint i = 0; i < 256; i++)
        {
            uint c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }

    internal static uint Compute(ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFFu;
        foreach (byte b in data) crc = Table[(crc ^ b) & 0xFF] ^ (crc >> 8);
        return crc ^ 0xFFFFFFFFu;
    }
}
