// 실게임 프레임 키트 대조기 (설계서 6.2 L1-b).
//
//   dotnet Sts2LiveFrame.Check.dll [--runs FOOL:3,IRONCLAD:1] [--seed LFCHK] [--agent-seed 1] [--god] [--max-steps 6000] [--kit 경로/Sts2LiveFrame.dll]
//                                  [--kit-fmt N]   (음성 대조: 키트만 관측 포맷을 N 으로 고정해 불일치가 잡히는지 본다)
//                                  [--combat-only] (W0 범위: 전투 결정만 대조)
//                                  [--grant SCROLL_BOXES,...] (첫 결정 전에 유물을 얻게 해 드문 화면을 강제: SCROLL_BOXES = 카드 묶음)
//   STS2_FORCE_CRYSTAL_SPHERE=1 을 주면 미지 방 이벤트가 전부 수정구가 된다(헤드리스 FakeScreens 의 핵대조용 스위치).
//   dotnet Sts2LiveFrame.Check.dll --golden 골든.jsonl [...]   골든 테이프 재생: 전 결정 종류 L1-b + 골든 cs_hash 사슬(Golden.cs)
//   dotnet Sts2LiveFrame.Check.dll --budget-selftest            인코딩 시간 예산(킬스위치) 시퀀스 시험(SelfTests.cs)
//
// 무작위 런 모드는 헤드리스로 무작위 합법 수 런을 진행하며 매 결정에서(전 결정 종류):
//   1. 키트: 헤드리스의 모델 객체로 LiveContext 를 리플렉션으로 채워 FrameKit.Capture — 실게임 경로(DecisionRules + 키트 접합부 + 링크된 인코더)
//   2. 기준: 헤드리스 Observation.Build(run, d, labels: false).Serialize() — 학습·평가 경로
// 를 실행하고 Parity.Compare 의 단언(바이트 일치(헤더 12·13·14 제외), 후보·핸들 일치, 전투 UID·행동 키 유일(C-IN-5), 길이 공식(C-IN-2),
// CRC, I-PURE, ExpectRoute)을 확인한다. 골든 FOOL 런에 없는 결정 종류(카드 묶음 등)와 다른 캐릭터를 여기서 덮는다.
// 하나라도 어긋나면 종료 코드 1.

using System.Diagnostics;
using System.Runtime.CompilerServices;
using Sts2Headless;

GameAssemblies.Register();
if (args.Contains("--budget-selftest"))
    return SelfTests.Budget(Check.Arg(args, "--kit", AppContext.GetData("Sts2LiveFrameDll") as string ?? "Sts2LiveFrame.dll"));
return args.Contains("--golden") ? GoldenCheck.Run(args) : Check.Run(args);

static class Check
{
    internal static string Arg(string[] args, string name, string def)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : def;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static int Run(string[] args)
    {
        var runs = Arg(args, "--runs", "FOOL:3,IRONCLAD:1").Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(x => x.Split(':')).Select(p => (ch: p[0], n: p.Length > 1 ? int.Parse(p[1]) : 1)).ToList();
        string seedPrefix = Arg(args, "--seed", "LFCHK");
        int agentSeed = int.Parse(Arg(args, "--agent-seed", "1"));
        int maxSteps = int.Parse(Arg(args, "--max-steps", "6000"));
        bool god = args.Contains("--god");
        bool combatOnly = args.Contains("--combat-only");
        var grant = Arg(args, "--grant", "").Split(',', StringSplitOptions.RemoveEmptyEntries);
        string kitDll = Arg(args, "--kit", AppContext.GetData("Sts2LiveFrameDll") as string ?? "Sts2LiveFrame.dll");
        string vocabDir = Path.GetDirectoryName(Path.GetFullPath(Vocab.DefaultPath))!;

        var sw = Stopwatch.StartNew();
        Bootstrap.Init();
        Vocab.Load();
        Observation.RouteSummary = true; Observation.Privileged = false; Observation.FutureContent = false; Observation.Oracle = false;
        Observation.FormatOverride = null;
        RunSession.LoopCut = true; RunSession.StallTurns = 0;      // 키트는 반복 국면 절단을 적용하고 무진행 판정패는 적용하지 않는다
        Console.WriteLine($"[check] 헤드리스 부팅 {sw.ElapsedMilliseconds} ms, 어휘 {Vocab.Count}");

        int? kitFmt = Arg(args, "--kit-fmt", "") is { Length: > 0 } kf ? int.Parse(kf) : null;
        var kit = new Kit(kitDll, vocabDir, AppContext.GetData("Sts2GameVersion") as string, kitFmt, loopCut: true);
        Console.WriteLine($"[check] 키트 {kitDll}");
        Console.WriteLine($"[check] KitInfo ok={kit.Info.Ok} why={kit.Info.Why ?? "-"} game={kit.Info.Game} rev={kit.Info.EncoderRev} vocab_n={kit.Info.VocabN} " +
                          $"vocab_sha={((string)kit.Info.VocabSha)[..Math.Min(12, ((string)kit.Info.VocabSha).Length)]} route_summary={kit.Info.RouteSummary} privileged={kit.Info.Privileged} " +
                          $"no_downside_n={kit.Info.NoDownsideN} compat_needs={kit.Info.CompatNeeds} compat_missing={((IReadOnlyList<string>)kit.Info.CompatMissing).Count} init_ms={kit.Info.InitMs:0.0}");
        foreach (string m in (IReadOnlyList<string>)kit.Info.CompatMissing) Console.WriteLine("  " + m);
        foreach (string n in (IReadOnlyList<string>)kit.Info.Notes) Console.WriteLine("  note: " + n);
        if (!(bool)kit.Info.Ok) return 1;

        var par = new Parity(50);
        int runNo = 0;
        foreach (var (ch, n) in runs)
            for (int i = 0; i < n; i++, runNo++)
            {
                string seed = $"{seedPrefix}{runNo}";
                var t0 = Stopwatch.StartNew();
                var (last, steps) = PlayOne(ch, seed, agentSeed + runNo, maxSteps, god, combatOnly, grant, kit, par);
                var s = RunSession.State;
                Console.WriteLine($"[check] {ch} {seed}: {last.Kind} 층 {s.TotalFloor} 결정 {steps}, 누적 불일치 {par.Failures} ({t0.ElapsedMilliseconds} ms)");
                if (kit.DisabledReason is { } why) { Console.WriteLine($"[check] 키트가 꺼짐: {why}"); par.Fail("키트가 꺼짐: " + why); break; }
            }

        Console.WriteLine();
        int frames = par.Print("[check]");
        Console.WriteLine(par.Failures == 0 && frames > 0 ? "[check] 통과" : "[check] 실패");
        return par.Failures == 0 && frames > 0 ? 0 : 1;
    }

    static (Decision last, int steps) PlayOne(string character, string seed, int agentSeed, int maxSteps, bool god, bool combatOnly, string[] grant, Kit kit, Parity par)
    {
        using var run = RunSession.Start(character, 10, seed);
        foreach (string id in grant)
        {
            var me = RunSession.State.Players[0];
            var relic = (MegaCrit.Sts2.Core.Models.RelicModel)MegaCrit.Sts2.Core.Models.ModelDb.GetById<MegaCrit.Sts2.Core.Models.RelicModel>(
                new MegaCrit.Sts2.Core.Models.ModelId("RELIC", id)).ToMutable();
            var t = Pump.Instance.Start(() => MegaCrit.Sts2.Core.Commands.RelicCmd.Obtain(relic, me));
            Pump.Instance.RunUntilIdle();
            if (t.IsFaulted) throw new InvalidOperationException($"--grant {id}: " + t.Exception!.GetBaseException().Message);
        }
        var rng = new Random(agentSeed);
        object? buffed = null;
        for (int i = 0; i < maxSteps; i++)
        {
            var d = run.GetDecision();
            if (d.Kind is DecisionKind.GameOver or DecisionKind.Stuck) return (d, i);
            if (god && d.Kind == DecisionKind.Combat) Buff(ref buffed);
            if (!combatOnly || d.Kind == DecisionKind.Combat)
            {
                byte[] want = Observation.Build(run, d, labels: false).Serialize();
                par.Compare(kit, run, d, want, $"{character}/{seed}#{i} {d.Kind}");
                if (!combatOnly) par.ProbeAuto(kit, run, d, $"{character}/{seed}#{i} {d.Kind}");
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

    internal static uint Crc32(byte[] data)
    {
        uint crc = 0xFFFFFFFFu;
        foreach (byte b in data)
        {
            crc ^= b;
            for (int k = 0; k < 8; k++) crc = (crc & 1) != 0 ? 0xEDB88320u ^ (crc >> 1) : crc >> 1;
        }
        return crc ^ 0xFFFFFFFFu;
    }
}
