// 실게임 프레임 키트 대조기 (설계서 6.2 L1-b 전투 부분).
//
//   dotnet Sts2LiveFrame.Check.dll [--runs FOOL:3,IRONCLAD:1] [--seed LFCHK] [--agent-seed 1] [--god] [--max-steps 6000] [--kit 경로/Sts2LiveFrame.dll]
//                                  [--kit-fmt N]   (음성 대조: 키트만 관측 포맷을 N 으로 고정해 불일치가 잡히는지 본다)
//
// 헤드리스로 무작위 합법 수 런을 진행하며 매 전투 결정에서:
//   1. 키트: FrameKit.Capture(LiveContext.Combat) — 실게임 경로(키트의 후보 열거 + 키트의 접합부 + 링크된 인코더)
//   2. 기준: 헤드리스 Observation.Build(run, d, labels: false).Serialize() — 학습·평가 경로
// 를 실행하고 다음을 단언한다.
//   - 바이트 일치(헤더 12·13·14 제외: 승리 전투 누적 수, 결정 순번, 어휘 밖 키 누적 수는 호스트별 카운터라 설계서 L2-b 와 같이 뺀다)
//   - 후보 수·후보 종류·후보 객체(A·B 참조) 일치, 핸들 길이 = 후보 수
//   - 전투 카드 후보의 카드 UID 존재, 대상이 있으면 대상 UID 존재, (종류, 카드 UID, 대상 UID, 포션 슬롯) 키 유일(계약 C-IN-5)
//   - 바이트 길이 = 4 × (34 + 토큰 × (5 + 특징 + 2) + 후보 × (5 + 후보 특징) + 1)(계약 C-IN-2), CRC 일치
//   - I-PURE 위반 0
// 하나라도 어긋나면 종료 코드 1.

using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using Sts2Headless;

GameAssemblies.Register();
return Check.Run(args);

static class Check
{
    static string Arg(string[] args, string name, string def)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : def;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    public static int Run(string[] args)
    {
        var runs = Arg(args, "--runs", "FOOL:3,IRONCLAD:1").Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(x => x.Split(':')).Select(p => (ch: p[0], n: p.Length > 1 ? int.Parse(p[1]) : 1)).ToList();
        string seedPrefix = Arg(args, "--seed", "LFCHK");
        int agentSeed = int.Parse(Arg(args, "--agent-seed", "1"));
        int maxSteps = int.Parse(Arg(args, "--max-steps", "6000"));
        bool god = args.Contains("--god");
        string kitDll = Arg(args, "--kit", AppContext.GetData("Sts2LiveFrameDll") as string ?? "Sts2LiveFrame.dll");
        string vocabDir = Path.GetDirectoryName(Path.GetFullPath(Vocab.DefaultPath))!;

        var sw = Stopwatch.StartNew();
        Bootstrap.Init();
        Vocab.Load();
        Observation.RouteSummary = true; Observation.Privileged = false; Observation.FutureContent = false; Observation.Oracle = false;
        Observation.FormatOverride = null;
        RunSession.LoopCut = false; RunSession.StallTurns = 0;      // 키트는 이 둘을 적용하지 않는다(LiveRules.cs 머리말)
        Console.WriteLine($"[check] 헤드리스 부팅 {sw.ElapsedMilliseconds} ms, 어휘 {Vocab.Count}");

        int? kitFmt = Arg(args, "--kit-fmt", "") is { Length: > 0 } kf ? int.Parse(kf) : null;
        var kit = new Kit(kitDll, vocabDir, AppContext.GetData("Sts2GameVersion") as string, kitFmt);
        Console.WriteLine($"[check] 키트 {kitDll}");
        Console.WriteLine($"[check] KitInfo ok={kit.Info.Ok} why={kit.Info.Why ?? "-"} game={kit.Info.Game} rev={kit.Info.EncoderRev} vocab_n={kit.Info.VocabN} " +
                          $"vocab_sha={((string)kit.Info.VocabSha)[..Math.Min(12, ((string)kit.Info.VocabSha).Length)]} route_summary={kit.Info.RouteSummary} privileged={kit.Info.Privileged} " +
                          $"compat_needs={kit.Info.CompatNeeds} compat_missing={((IReadOnlyList<string>)kit.Info.CompatMissing).Count} init_ms={kit.Info.InitMs:0.0}");
        foreach (string m in (IReadOnlyList<string>)kit.Info.CompatMissing) Console.WriteLine("  " + m);
        foreach (string n in (IReadOnlyList<string>)kit.Info.Notes) Console.WriteLine("  note: " + n);
        if (!(bool)kit.Info.Ok) return 1;

        var st = new Stats();
        int runNo = 0;
        foreach (var (ch, n) in runs)
            for (int i = 0; i < n; i++, runNo++)
            {
                string seed = $"{seedPrefix}{runNo}";
                var t0 = Stopwatch.StartNew();
                var (last, steps) = PlayOne(ch, seed, agentSeed + runNo, maxSteps, god, kit, st);
                var s = RunSession.State;
                Console.WriteLine($"[check] {ch} {seed}: {last.Kind} 층 {s.TotalFloor} 결정 {steps}, 누적 전투 프레임 {st.Frames} 불일치 {st.Failures} ({t0.ElapsedMilliseconds} ms)");
                if (kit.DisabledReason is { } why) { Console.WriteLine($"[check] 키트가 꺼짐: {why}"); st.Failures++; break; }
            }

        Console.WriteLine();
        Console.WriteLine($"[check] 전투 프레임 {st.Frames}, 바이트 일치 {st.ByteEqual}, 후보·핸들 일치 {st.CandEqual}, 불일치 합계 {st.Failures}");
        Console.WriteLine($"[check] 헤더 12 다름 {st.HeaderDiff[12]} · 13 다름 {st.HeaderDiff[13]} · 14 다름 {st.HeaderDiff[14]} (대조 제외 열)");
        Console.WriteLine($"[check] 키트 null 반환 {st.KitNull}, I-PURE 위반 {st.PurityFail}, DrawTop {string.Join(" ", st.DrawTop.Select(kv => $"{kv.Key}={kv.Value}"))}");
        Console.WriteLine($"[check] 포맷 {string.Join(" ", st.Formats.Select(kv => $"{kv.Key}={kv.Value}"))}, 토큰 평균 {(st.Frames > 0 ? st.Tokens / (double)st.Frames : 0):0.0}, 후보 평균 {(st.Frames > 0 ? st.Cands / (double)st.Frames : 0):0.0}");
        if (st.EncodeMs.Count > 0)
        {
            var ms = st.EncodeMs.OrderBy(x => x).ToList();
            double P(double q) => ms[Math.Min(ms.Count - 1, (int)Math.Floor(q * ms.Count))];
            Console.WriteLine($"[check] 키트 인코딩 ms(헤드리스 프로세스, 첫 3프레임 제외 전) p50 {P(0.5):0.00} p90 {P(0.9):0.00} p99 {P(0.99):0.00} max {ms[^1]:0.00}");
        }
        foreach (var f in st.Examples.Take(10)) Console.WriteLine("  " + f);
        Console.WriteLine(st.Failures == 0 && st.Frames > 0 ? "[check] 통과" : "[check] 실패");
        return st.Failures == 0 && st.Frames > 0 ? 0 : 1;
    }

    sealed class Stats
    {
        public int Frames, ByteEqual, CandEqual, Failures, KitNull, PurityFail;
        public long Tokens, Cands;
        public readonly int[] HeaderDiff = new int[Observation.HeaderInts];
        public readonly Dictionary<string, int> DrawTop = new();
        public readonly Dictionary<int, int> Formats = new();
        public readonly List<double> EncodeMs = new();
        public readonly List<string> Examples = new();
        public void Fail(string why) { Failures++; if (Examples.Count < 50) Examples.Add(why); }
    }

    static (Decision last, int steps) PlayOne(string character, string seed, int agentSeed, int maxSteps, bool god, Kit kit, Stats st)
    {
        using var run = RunSession.Start(character, 10, seed);
        var rng = new Random(agentSeed);
        object? buffed = null;
        for (int i = 0; i < maxSteps; i++)
        {
            var d = run.GetDecision();
            if (d.Kind is DecisionKind.GameOver or DecisionKind.Stuck) return (d, i);
            if (d.Kind == DecisionKind.Combat)
            {
                if (god) Buff(ref buffed);
                Compare(run, d, kit, st, $"{character}/{seed}#{i}");
                if (kit.DisabledReason != null) return (d, i);
            }
            int j = rng.Next(d.Choices.Count);
            if (d.Kind == DecisionKind.Combat && d.Choices.Count > 1)
                j = rng.NextDouble() < 0.15 ? d.Choices.Count - 1 : rng.Next(d.Choices.Count - 1);
            if (d.Kind == DecisionKind.CardSelect && d.Choices[^1].Kind == ActionKind.ConfirmSelection && d.Choices.Count > 1)
                j = rng.NextDouble() < 0.3 ? d.Choices.Count - 1 : rng.Next(d.Choices.Count - 1);
            run.Choose(d, j);
        }
        return (new Decision(DecisionKind.Stuck) { Context = "step limit" }, maxSteps);
    }

    static void Compare(RunSession run, Decision d, Kit kit, Stats st, string where)
    {
        dynamic? f = kit.Capture();
        byte[] want = Observation.Build(run, d, labels: false).Serialize();
        st.Frames++;
        if (f == null) { st.KitNull++; st.Fail($"{where}: 키트가 null ({kit.LastError ?? "사유 없음"})"); return; }

        byte[] got = f.Bytes;
        var meta = f.Meta;
        st.EncodeMs.Add((double)meta.EncodeMs);
        st.DrawTop[(string)meta.DrawTop] = st.DrawTop.GetValueOrDefault((string)meta.DrawTop) + 1;
        st.Formats[(int)meta.Format] = st.Formats.GetValueOrDefault((int)meta.Format) + 1;
        st.Tokens += (int)f.NumTokens; st.Cands += (int)f.NumCands;
        if (!(bool)meta.PurityOk) { st.PurityFail++; st.Fail($"{where}: I-PURE {string.Join(", ", (IReadOnlyList<string>)meta.PurityDiffs)}"); }

        // 바이트(헤더 12·13·14 제외)
        bool lenOk = got.Length == want.Length;
        int firstDiff = -1;
        if (lenOk)
            for (int k = 0; k < got.Length; k++)
            {
                if (got[k] == want[k]) continue;
                int word = k / 4;
                if (word < Observation.HeaderInts && word is 12 or 13 or 14) { st.HeaderDiff[word]++; k = word * 4 + 3; continue; }
                firstDiff = k; break;
            }
        if (lenOk && firstDiff < 0) st.ByteEqual++;
        else st.Fail($"{where}: 바이트 다름(길이 키트 {got.Length} / 기준 {want.Length}, 첫 차이 바이트 {firstDiff}{(firstDiff >= 0 && firstDiff < Observation.HeaderInts * 4 ? $" = 헤더 {firstDiff / 4}" : "")})");

        // 바이트 길이 공식(C-IN-2)과 CRC
        int fmt = BitConverter.ToInt32(got, 0), ntok = BitConverter.ToInt32(got, 8), ncand = BitConverter.ToInt32(got, 12);
        int tf = fmt >= 29 ? Observation.TokFeats29 : fmt >= 27 ? Observation.TokFeats27 : Observation.TokFeats;
        int cf = fmt >= 29 ? Observation.CandFeats29 : Observation.CandFeats26;
        int expect = 4 * (Observation.HeaderInts + ntok * (Observation.TokInts + tf + Observation.TokPriv) + ncand * (Observation.CandInts + cf) + 1);
        if (got.Length != expect) st.Fail($"{where}: 길이 공식 위반 {got.Length} != {expect} (fmt {fmt}, tok {ntok}, cand {ncand})");
        if (ntok != (int)f.NumTokens || ncand != (int)f.NumCands || ncand != d.Choices.Count) st.Fail($"{where}: 헤더 토큰·후보 수 불일치");
        if ((uint)meta.Crc32 != Crc32(got)) st.Fail($"{where}: CRC 불일치");

        // 후보·핸들
        var handles = (System.Collections.IList)f.Handles;
        bool candOk = handles.Count == d.Choices.Count;
        var keys = new HashSet<(int, uint?, uint?, int?)>();
        for (int k = 0; candOk && k < handles.Count; k++)
        {
            dynamic h = handles[k]!;
            var ch = d.Choices[k];
            if ((int)h.Index != k || (int)h.Kind != (int)ch.Kind || !ReferenceEquals((object?)h.A, ch.A) || !ReferenceEquals((object?)h.B, ch.B)) { candOk = false; break; }
            uint? cu = h.CardUid; uint? tu = h.TargetUid; int? ps = h.PotionSlot;
            if (ch.Kind == ActionKind.PlayCard && cu == null) st.Fail($"{where}: 카드 후보 {k} 의 카드 UID 없음 ({ch.Label})");
            if (ch.B != null && tu == null) st.Fail($"{where}: 후보 {k} 의 대상 UID 없음 ({ch.Label})");
            if (ch.Kind == ActionKind.UsePotion && ps == null) st.Fail($"{where}: 포션 후보 {k} 의 슬롯 없음 ({ch.Label})");
            if (!keys.Add(((int)ch.Kind, cu, tu, ps))) st.Fail($"{where}: 행동 키 중복 ({ch.Label})");
        }
        if (candOk) st.CandEqual++;
        else st.Fail($"{where}: 후보·핸들 불일치 (키트 {handles.Count} / 기준 {d.Choices.Count})");
    }

    static void Buff(ref object? buffed)
    {
        var cs = MegaCrit.Sts2.Core.Combat.CombatManager.Instance.DebugOnlyGetState();
        if (cs == null || ReferenceEquals(cs, buffed)) return;
        buffed = cs;
        var me = RunSession.State.Players[0].Creature;
        var ctx = new MegaCrit.Sts2.Core.GameActions.Multiplayer.ThrowingPlayerChoiceContext();
        Pump.Instance.Start(async () =>
        {
            await MegaCrit.Sts2.Core.Commands.PowerCmd.Apply<MegaCrit.Sts2.Core.Models.Powers.PlatingPower>(ctx, me, 999m, me, null);
            await MegaCrit.Sts2.Core.Commands.PowerCmd.Apply<MegaCrit.Sts2.Core.Models.Powers.RegenPower>(ctx, me, 999m, me, null);
        });
        Pump.Instance.RunUntilIdle();
    }

    static uint Crc32(byte[] data)
    {
        uint crc = 0xFFFFFFFFu;
        foreach (byte b in data)
        {
            crc ^= b;
            for (int k = 0; k < 8; k++) crc = (crc & 1) != 0 ? 0xEDB88320u ^ (crc >> 1) : crc >> 1;
        }
        return crc ^ 0xFFFFFFFFu;
    }

    /// <summary>키트를 DLL 경로로 적재해 리플렉션으로 부른다(실게임 모드와 같은 방식).</summary>
    sealed class Kit
    {
        readonly MethodInfo _capture;
        readonly object _combatCtx;
        readonly Type _fk;
        public readonly dynamic Info;

        public Kit(string dll, string vocabDir, string? gameVersion, int? obsFormat)
        {
            var asm = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(dll));
            _fk = asm.GetType("Sts2LiveFrame.FrameKit", throwOnError: true)!;
            var optT = asm.GetType("Sts2LiveFrame.KitOptions", throwOnError: true)!;
            var opts = Activator.CreateInstance(optT)!;
            optT.GetProperty("RunningGameVersion")!.SetValue(opts, gameVersion);
            optT.GetProperty("HardBudgetMs")!.SetValue(opts, 0.0);      // 이 서버의 시간은 실게임 PC 예산과 무관
            optT.GetProperty("ObsFormat")!.SetValue(opts, obsFormat);
            Info = _fk.GetMethod("Init")!.Invoke(null, new[] { vocabDir, opts })!;
            _capture = _fk.GetMethod("Capture")!;
            _combatCtx = asm.GetType("Sts2LiveFrame.LiveContext", throwOnError: true)!.GetField("Combat")!.GetValue(null)!;
        }

        public object? Capture() => _capture.Invoke(null, new[] { _combatCtx });
        public string? DisabledReason => (string?)_fk.GetProperty("DisabledReason")!.GetValue(null);
        public string? LastError => (string?)_fk.GetProperty("LastError")!.GetValue(null);
    }
}
