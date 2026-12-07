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
    /// <summary>경고만 남기는 인코딩 시간(ms). 설계서 4.2.5 의 p99 목표.</summary>
    public double SoftBudgetMs { get; init; } = 5.0;
    /// <summary>이 시간(ms)을 넘기면 키트를 끈다(60fps 한 프레임). 0 이하면 끄지 않는다.</summary>
    public double HardBudgetMs { get; init; } = 16.6;
    /// <summary>예산 검사에서 빼는 첫 포착 수(JIT 예열).</summary>
    public int WarmupCaptures { get; init; } = 3;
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
}

/// <summary>
/// 모드가 채우는 결정 문맥. 전투 턴에는 비어 있다(키트가 Player 에서 직접 읽는다). 화면 결정(Wave 2)에는 모드의 화면 기술자가
/// 이미 찾아 둔 모델 객체(대기 중인 선택, 보상 묶음, 미니게임 ...)가 들어간다(설계서 부록 C).
/// </summary>
public sealed class LiveContext
{
    public static readonly LiveContext Combat = new();
}

/// <summary>후보 하나의 실게임 핸들. 후보 순서와 같은 순서·같은 길이.</summary>
public sealed class LiveHandle
{
    /// <summary>후보 번호 = 응답의 best.cand.</summary>
    public int Index { get; internal init; }
    /// <summary>ActionKind 값(EndTurn 1, PlayCard 2, UsePotion 3 ...; 와이어 handles[i].k).</summary>
    public int Kind { get; internal init; }
    /// <summary>실제 객체 참조(카드, 포션 ...). 모드가 실행·HUD 인덱스 계산에 쓴다.</summary>
    public object? A { get; internal init; }
    /// <summary>대상 생물(없으면 null).</summary>
    public object? B { get; internal init; }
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
}

public static class FrameKit
{
    static readonly object Gate = new();
    static KitInfo? _info;
    static KitOptions _options = new();
    static bool _ready;
    static int _mainThread = -1;
    static int _captures;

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
    /// 메인 스레드, 정착 지점에서만 호출. 결정 열거 → 인코딩 → 핸들 생성.
    /// 키트가 꺼져 있거나, 지원하지 않는 결정(Wave 0: 전투 턴 외 전부)이거나, 결정 지점이 아니면 null(모드는 현행 경로로 보낸다).
    /// </summary>
    public static LiveFrame? Capture(LiveContext context)
    {
        if (!_ready) return null;
        if (Environment.CurrentManagedThreadId != _mainThread) { LastError = "Capture called off the main thread"; return null; }
        try
        {
            var s = RunSession.State;
            if (s == null || s.Players.Count != 1) return null;     // 매니페스트 범위: 1인 런
            var me = s.Players[0];
            var run = LiveSession.For(s);
            Decision? d = LiveRules.Combat(me);
            if (d == null) return null;

            PurityProbe.Snapshot? before = _options.PurityCheck ? PurityProbe.Take(s, me) : null;
            var sw = Stopwatch.StartNew();
            var obs = Observation.Build(run, d, labels: false);
            byte[] bytes = obs.Serialize();
            sw.Stop();
            List<string> diffs = before != null ? PurityProbe.Diff(before, PurityProbe.Take(s, me)) : new();
            double ms = sw.Elapsed.TotalMilliseconds;
            run.Steps++;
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
                });
                labels.Add(Label(ch));
            }

            var cm = CombatManager.Instance;
            var frame = new LiveFrame
            {
                Bytes = bytes, Kind = (int)d.Kind, NumTokens = obs.NumTokens, NumCands = obs.NumCands,
                Handles = handles, Labels = labels,
                Meta = new FrameMeta
                {
                    Format = obs.Header[0], ExpectRoute = false, DrawTop = LivePatches.DrawTopState(), EncodeMs = ms,
                    PurityChecked = before != null, PurityOk = diffs.Count == 0, PurityDiffs = diffs,
                    Crc32 = Crc32.Compute(bytes), CombatUid = cm.CurrentCombatId?.Value,
                    Round = me.Creature.CombatState?.RoundNumber ?? 0, Turn = me.PlayerCombatState?.TurnNumber ?? 0,
                    VocabMissing = obs.Header[14], Step = run.Steps,
                },
            };

            // 꺼짐 조건(설계서 4.2.5). 프레임은 그대로 돌려줘 모드가 사유와 함께 기록하게 한다.
            if (diffs.Count > 0) Disable("I-PURE violation: " + string.Join(", ", diffs));
            else if (_options.HardBudgetMs > 0 && _captures > _options.WarmupCaptures && ms > _options.HardBudgetMs)
                Disable($"encode {ms:0.0} ms > hard budget {_options.HardBudgetMs} ms");
            return frame;
        }
        catch (Exception e)
        {
            LastError = "capture threw: " + e.GetBaseException().GetType().Name + ": " + e.GetBaseException().Message;
            return null;
        }
    }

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
    static int CandFeatsFor(int? fmt) => fmt switch { >= 29 => Observation.CandFeats29, null => 0, _ => Observation.CandFeats26 };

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

/// <summary>런 단위 키트 상태(헤드리스 RunSession 인스턴스에 해당). 런 상태 객체가 바뀌면 새로 만든다.</summary>
internal static class LiveSession
{
    static object? _state;
    static RunSession _run = new();

    internal static RunSession For(object state)
    {
        if (!ReferenceEquals(state, _state))
        {
            _state = state;
            _run = new RunSession();
            RewardsFlow.Reset();
            FakeScreens.CrystalSphere = null;
            AgentCardSelector.UsingPotion = null;
        }
        return _run;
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
