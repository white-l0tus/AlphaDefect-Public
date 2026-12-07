// L1-b 인코더 이중 경로 대조 — 전 결정 종류 (설계서 6.2 L1-b, 7절 G2, Wave 2 W2-2).
//
//   dotnet Sts2LiveFrame.Check.dll --golden 골든.jsonl [골든2.jsonl ...] [--kit 경로/Sts2LiveFrame.dll] [--max-fail 20]
//
// 골든 테이프(sts2-research experiments/parity/golden/witness.jsonl: 풀 10런, C# 행동 인덱스 열, 7,871프레임)를 헤드리스에서 재생하며
// 매 결정에서:
//   1. 기준: 헤드리스 Observation.Build(run, d, labels: false).Serialize() — 학습·평가 경로. 공개 해시(golden_replay.py 의 pub_hash)가
//      골든 cs_hash[t] 와 같아야 한다(헤드리스 동작 불변 + 이 재생기가 serve 와 같은 길을 걷는다는 확인).
//   2. 키트: 헤드리스의 모델 객체로 LiveContext 를 리플렉션으로 채워(모드와 같은 방식) FrameKit.Capture 를 부른다.
// 단언(결정 종류마다 집계):
//   - 키트가 프레임을 냈다(null·Auto 아님), 바이트 일치(헤더 12·13·14 제외: 호스트별 누적 카운터 — 설계서 L2-b 와 같다)
//   - 후보 수, 후보마다 종류·A(참조)·B(참조, 강화 미리보기 사본은 카드 ID·강화 수)·Slot·Ref·Key·F0–F2 일치(후보 목록 100% 일치)
//   - 전투 후보: 카드 UID, 생물 대상 UID, 포션 슬롯 존재
//   - 길이 공식(C-IN-2), CRC, I-PURE 위반 0, ExpectRoute 와 실제 경로 요약 토큰(종류 14) 존재 일치
// 하나라도 어긋나면 종료 코드 1.

using System.Diagnostics;
using System.Text.Json;
using MegaCrit.Sts2.Core.Models;
using Sts2Headless;

static class GoldenCheck
{

    internal static int Run(string[] args)
    {
        var files = args.Where(a => a.EndsWith(".jsonl", StringComparison.Ordinal)).ToList();
        string kitDll = Check.Arg(args, "--kit", AppContext.GetData("Sts2LiveFrameDll") as string ?? "Sts2LiveFrame.dll");
        int maxFail = int.Parse(Check.Arg(args, "--max-fail", "20"));
        string vocabDir = Path.GetDirectoryName(Path.GetFullPath(Vocab.DefaultPath))!;
        var recs = files.SelectMany(f => File.ReadLines(f)).Where(l => l.Trim().Length > 0).Select(l => JsonDocument.Parse(l).RootElement.Clone()).ToList();

        var sw = Stopwatch.StartNew();
        Bootstrap.Init();
        Vocab.Load();
        Console.WriteLine($"[golden] 헤드리스 부팅 {sw.ElapsedMilliseconds} ms, 어휘 {Vocab.Count}, 레코드 {recs.Count}");
        var kit = new Kit(kitDll, vocabDir, AppContext.GetData("Sts2GameVersion") as string, null, loopCut: true);
        Console.WriteLine($"[golden] 키트 {kitDll}");
        Console.WriteLine($"[golden] KitInfo ok={kit.Info.Ok} why={kit.Info.Why ?? "-"} game={kit.Info.Game} rev={kit.Info.EncoderRev} vocab_n={kit.Info.VocabN} " +
                          $"no_downside_n={kit.Info.NoDownsideN} loop_cut={kit.Info.LoopCut} compat_needs={kit.Info.CompatNeeds} " +
                          $"compat_missing={((IReadOnlyList<string>)kit.Info.CompatMissing).Count} init_ms={kit.Info.InitMs:0.0}");
        foreach (string n in (IReadOnlyList<string>)kit.Info.Notes) Console.WriteLine("  note: " + n);
        if (!(bool)kit.Info.Ok) return 1;

        var par = new Parity(maxFail);
        int hashFrames = 0, hashOk = 0, chainRunsOk = 0;

        foreach (var g in recs)
        {
            string id = g.GetProperty("id").GetString()!;
            var reset = g.GetProperty("reset");
            var tape = g.GetProperty("tape").EnumerateArray().Select(x => x.GetInt32()).ToList();
            var chain = g.GetProperty("cs_hash").EnumerateArray().Select(x => x.GetString()!).ToList();
            ApplyReset(reset);
            var t0 = Stopwatch.StartNew();
            int firstHashDiff = -1;
            using (var run = RunSession.Start(reset.GetProperty("character").GetString()!, reset.GetProperty("ascension").GetInt32(), reset.GetProperty("seed").GetString()!))
            {
                for (int t = 0; t < chain.Count; t++)
                {
                    var d = run.GetDecision();
                    byte[] want = Observation.Build(run, d, labels: false).Serialize();
                    hashFrames++;
                    if (PubHash(want) == chain[t]) hashOk++;
                    else if (firstHashDiff < 0) { firstHashDiff = t; par.Fail($"{id}#{t}: 헤드리스 공개 해시가 골든 cs_hash 와 다름({d.Kind})"); }
                    if (d.Kind is not (DecisionKind.GameOver or DecisionKind.Stuck)) par.Compare(kit, run, d, want, $"{id}#{t} {d.Kind}");
                    if (firstHashDiff >= 0 || t >= tape.Count) break;
                    if (tape[t] < 0 || tape[t] >= d.Choices.Count) { par.Fail($"{id}#{t}: 테이프 행동 {tape[t]} 이 후보 {d.Choices.Count} 개 밖"); break; }
                    run.Choose(d, tape[t]);
                }
            }
            if (firstHashDiff < 0) chainRunsOk++;
            Console.WriteLine($"[golden] {id}: 프레임 {chain.Count}, cs_hash 사슬 {(firstHashDiff < 0 ? "일치" : $"불일치(첫 스텝 {firstHashDiff})")}, 누적 불일치 {par.Failures} ({t0.ElapsedMilliseconds} ms)");
            if (kit.DisabledReason is { } why) { par.Fail($"키트가 꺼짐: {why}"); break; }
        }

        Console.WriteLine();
        Console.WriteLine($"[golden] cs_hash 사슬: 런 {chainRunsOk}/{recs.Count}, 프레임 {hashOk}/{hashFrames}");
        int frames = par.Print("[golden]");
        bool ok = par.Failures == 0 && frames > 0 && chainRunsOk == recs.Count;
        Console.WriteLine(ok ? "[golden] 통과" : "[golden] 실패");
        return ok ? 0 : 1;
    }

    /// <summary>serve 의 reset 처리(Server.cs)와 같은 전역 설정.</summary>
    static void ApplyReset(JsonElement req)
    {
        bool B(string k) => req.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.True;
        Observation.RouteSummary = B("route_summary");
        RewardsFlow.AutoGold = !(req.TryGetProperty("auto_gold", out var ag) && ag.ValueKind == JsonValueKind.False);
        Observation.Privileged = B("privileged");
        Observation.FutureContent = B("future_content");
        Observation.Oracle = B("oracle");
        Observation.FormatOverride = req.TryGetProperty("obs_format", out var of) && of.ValueKind == JsonValueKind.Number ? of.GetInt32() : null;
        RunSession.LoopCut = B("loop_cut");
        RunSession.StallTurns = req.TryGetProperty("stall_turns", out var st) && st.ValueKind == JsonValueKind.Number ? st.GetInt32() : 0;
        RewardsFlow.AutoRelics = !(req.TryGetProperty("auto_relics", out var ar) && ar.ValueKind == JsonValueKind.False);
        ActStart.Export = B("snapshots"); ActStart.Pending = null;
        HeadlessRun.Mode = MegaCrit.Sts2.Core.Runs.GameMode.Standard;
        HeadlessRun.BonusHp = 0;
    }

    /// <summary>golden_replay.py 의 pub_hash: 헤더 12·14 를 0 으로, 토큰 정수·특징 + 후보 정수·특징의 BLAKE2b-64.</summary>
    internal static string PubHash(byte[] raw) => Parity.PubHash(raw);
}

/// <summary>키트 대 헤드리스 결정 하나의 대조와 종류별 집계(골든 모드와 무작위 런 모드가 함께 쓴다).</summary>
sealed class Parity(int maxFail)
{
    sealed class KindStats
    {
        public int Frames, ByteEqual, CandEqual, KitNull, KitAuto;
        public readonly List<double> Ms = new();
    }

    readonly SortedDictionary<DecisionKind, KindStats> _stats = new();
    readonly List<string> _fails = new();
    public int Failures, Purity, RouteMismatch, HeaderDiff13;

    public void Fail(string why) { Failures++; if (_fails.Count < maxFail) _fails.Add(why); }

    /// <summary>종류별 표와 불일치 예를 찍고 대조한 프레임 수를 돌려준다.</summary>
    public int Print(string tag)
    {
        Console.WriteLine($"{tag} {"종류",-11} {"프레임",6} {"바이트일치",9} {"후보일치",8} {"null",5} {"auto",5}  키트 인코딩 ms p50 / p99 / max");
        int frames = 0, byteEq = 0, candEq = 0;
        foreach (var (kind, s) in _stats)
        {
            var ms = s.Ms.OrderBy(x => x).ToList();
            double P(double q) => ms.Count == 0 ? 0 : ms[Math.Min(ms.Count - 1, (int)Math.Floor(q * ms.Count))];
            Console.WriteLine($"{tag} {kind,-11} {s.Frames,6} {s.ByteEqual,9} {s.CandEqual,8} {s.KitNull,5} {s.KitAuto,5}  {P(0.5):0.00} / {P(0.99):0.00} / {(ms.Count > 0 ? ms[^1] : 0):0.00}");
            frames += s.Frames; byteEq += s.ByteEqual; candEq += s.CandEqual;
        }
        Console.WriteLine($"{tag} {"합계",-11} {frames,6} {byteEq,9} {candEq,8}   바이트 일치율 {(frames > 0 ? 100.0 * byteEq / frames : 0):0.000}% · 후보 일치율 {(frames > 0 ? 100.0 * candEq / frames : 0):0.000}%");
        Console.WriteLine($"{tag} I-PURE 위반 {Purity}, ExpectRoute 불일치 {RouteMismatch}, 헤더 13 다름(대조 제외) {HeaderDiff13}, Auto 탐침 {AutoProbes}, 불일치 합계 {Failures}");
        foreach (var f in _fails) Console.WriteLine("  " + f);
        return frames;
    }

    /// <summary>헤드리스의 현재 결정에 해당하는 LiveContext(모드가 화면에서 넘길 값과 같은 객체).</summary>
    static object ContextFor(Kit kit, RunSession run, Decision d)
    {
        if (d.Kind == DecisionKind.Combat) return kit.CombatContext;
        var p = new List<KeyValuePair<string, object?>>();
        void Put(string k, object? v) => p.Add(new(k, v));
        // 보상 묶음 뷰: 보상 화면에서 받는 도중에 열린 화면(카드 보상, 유물 보상이 연 선택 ...)
        if (d.Kind != DecisionKind.Rewards && RewardsFlow.ActiveSet is { } aset)
        {
            Put("RewardSet", aset); Put("ActiveReward", RewardsFlow.ActiveChoice);
            Put("RewardAttempted", RewardsFlow.ActiveAttempted?.ToList());
        }
        string screen;
        switch (d.Kind)
        {
            case DecisionKind.CardSelect:
            {
                screen = "CardSelect";
                var pc = run.Selector.Pending!;
                Put("SelectOptions", pc.Options); Put("SelectMin", pc.Min); Put("SelectMax", pc.Max); Put("SelectCancelable", pc.Cancelable);
                Put("SelectedIndices", run.SelectedIndices.ToList());
                Put("SelectPromptTable", pc.Info?.PromptTable); Put("SelectPromptKey", pc.Info?.PromptKey); Put("SelectMethod", pc.Info?.Method);
                Put("SelectEnchantment", pc.Info?.Enchantment); Put("SelectSource", pc.Info?.Source);
                Put("SelectCancelUsed", run.SelectCancelUsedHere);
                // UsingPotion 은 넣지 않는다: 키트의 포션 사용 전후 패치 경로를 검증한다
                break;
            }
            case DecisionKind.CardReward:
            {
                screen = "CardReward";
                var cr = FakeScreens.CardReward!;
                Put("RewardCards", cr.Cards.Select(c => c.Card).ToList()); Put("RewardAlternatives", cr.Alternatives);
                break;
            }
            case DecisionKind.Bundle: screen = "Bundle"; Put("Bundles", FakeScreens.Bundle!.Bundles); break;
            case DecisionKind.Rewards:
                screen = "Rewards";
                Put("RewardSet", RewardsFlow.Pending!.Set); Put("RewardAttempted", RewardsFlow.Pending.Attempted.ToList());
                break;
            case DecisionKind.Minigame: screen = "CrystalSphere"; Put("Minigame", FakeScreens.CrystalSphere); break;
            case DecisionKind.Event: screen = "Event"; break;                 // 키트 기본: EventSynchronizer.GetLocalEvent()
            case DecisionKind.RestSite: screen = "Rest"; break;               // 키트 기본: 동기화기 선택지 + 키트의 휴식 추적
            case DecisionKind.Shop: screen = "Shop"; Put("ShopFailed", run.FailedInRoom.ToList()); break;
            case DecisionKind.Treasure: screen = "Treasure"; break;           // 키트 기본: CurrentRelics, 상자 열림
            case DecisionKind.Map: screen = "Map"; break;
            default: throw new InvalidOperationException("결정 종류 " + d.Kind);
        }
        return kit.NewContext(screen, p);
    }

    /// <summary>키트 포착(want 는 같은 결정의 헤드리스 프레임)을 대조한다.</summary>
    public void Compare(Kit kit, RunSession run, Decision d, byte[] want, string where)
    {
        Action<string> fail = Fail;
        var st = _stats.TryGetValue(d.Kind, out var k0) ? k0 : _stats[d.Kind] = new KindStats();
        st.Frames++;
        dynamic? f = kit.Capture(ContextFor(kit, run, d));
        if (f == null) { st.KitNull++; fail($"{where}: 키트가 null ({kit.LastError ?? "사유 없음"})"); return; }
        if (f.Auto != null) { st.KitAuto++; fail($"{where}: 키트가 자동 단계 {f.Auto.Kind} 로 답함(헤드리스는 결정)"); return; }
        byte[] got = f.Bytes;
        var meta = f.Meta;
        st.Ms.Add((double)meta.EncodeMs);
        if (!(bool)meta.PurityOk) { Purity++; fail($"{where}: I-PURE {string.Join(", ", (IReadOnlyList<string>)meta.PurityDiffs)}"); }

        // 바이트(헤더 12·13·14 제외)
        bool lenOk = got.Length == want.Length;
        int firstDiff = -1;
        if (lenOk)
            for (int k = 0; k < got.Length; k++)
            {
                if (got[k] == want[k]) continue;
                int word = k / 4;
                if (word is 12 or 13 or 14) { if (word == 13) HeaderDiff13++; k = word * 4 + 3; continue; }
                firstDiff = k; break;
            }
        if (lenOk && firstDiff < 0) st.ByteEqual++;
        else fail($"{where}: 바이트 다름(길이 키트 {got.Length} / 기준 {want.Length}, 첫 차이 바이트 {firstDiff}{(firstDiff >= 0 && firstDiff < Observation.HeaderInts * 4 ? $" = 헤더 {firstDiff / 4}" : "")})");

        // 길이 공식(C-IN-2)·CRC·ExpectRoute
        int fmt = BitConverter.ToInt32(got, 0), ntok = BitConverter.ToInt32(got, 8), ncand = BitConverter.ToInt32(got, 12);
        int tf = fmt >= 29 ? Observation.TokFeats29 : fmt >= 27 ? Observation.TokFeats27 : Observation.TokFeats;
        int cf = fmt >= 29 ? Observation.CandFeats29 : fmt >= 26 ? Observation.CandFeats26 : Observation.CandFeats;   // 후보 특징: 12, 포맷 26+ 14, 29 20
        int expect = 4 * (Observation.HeaderInts + ntok * (Observation.TokInts + tf + Observation.TokPriv) + ncand * (Observation.CandInts + cf) + 1);
        if (got.Length != expect) fail($"{where}: 길이 공식 위반 {got.Length} != {expect}");
        if (ncand != d.Choices.Count || ncand != (int)f.NumCands || ntok != (int)f.NumTokens) fail($"{where}: 헤더 토큰·후보 수 불일치");
        if ((uint)meta.Crc32 != Check.Crc32(got)) fail($"{where}: CRC 불일치");
        bool route = false;
        for (int k = 0; k < ntok && !route; k++) route = BitConverter.ToInt32(got, 4 * (Observation.HeaderInts + k * Observation.TokInts)) == (int)TokenKind.RouteSummary;
        if ((bool)meta.ExpectRoute != route) { RouteMismatch++; fail($"{where}: ExpectRoute {(bool)meta.ExpectRoute} 인데 경로 요약 토큰 {(route ? "있음" : "없음")}"); }

        // 후보·핸들(전투는 행동 키 (종류, 카드 UID, 대상 UID, 포션 슬롯) 유일 — 계약 C-IN-5)
        var handles = (System.Collections.IList)f.Handles;
        var keys = new HashSet<(int, uint?, uint?, int?)>();
        string? why = handles.Count != d.Choices.Count ? $"핸들 {handles.Count} / 후보 {d.Choices.Count}" : null;
        for (int k = 0; why == null && k < handles.Count; k++)
        {
            dynamic h = handles[k]!;
            var ch = d.Choices[k];
            int? slot = h.Slot;
            if ((int)h.Index != k) why = $"#{k} Index {(int)h.Index}";
            else if ((int)h.Kind != (int)ch.Kind) why = $"#{k} 종류 {(int)h.Kind} / {ch.Kind}";
            else if (!ReferenceEquals((object?)h.A, ch.A)) why = $"#{k} A 다름 ({ch.Label})";
            else if (!SameB((object?)h.B, ch.B)) why = $"#{k} B 다름 ({ch.Label})";
            else if ((slot ?? -1) != ch.Slot) why = $"#{k} Slot {slot} / {ch.Slot} ({ch.Label})";
            else if (!ReferenceEquals((object?)h.Ref, ch.Ref)) why = $"#{k} Ref 다름 ({ch.Label})";
            else if ((string?)h.Key != ch.Key) why = $"#{k} Key {(string?)h.Key} / {ch.Key}";
            else if ((float)h.F0 != ch.F0 || (float)h.F1 != ch.F1 || (float)h.F2 != ch.F2) why = $"#{k} F0–F2 다름 ({ch.Label})";
            if (why != null || d.Kind != DecisionKind.Combat) continue;
            if (ch.Kind == ActionKind.PlayCard && (uint?)h.CardUid == null) why = $"#{k} 카드 UID 없음 ({ch.Label})";
            else if (ch.B is MegaCrit.Sts2.Core.Entities.Creatures.Creature && (uint?)h.TargetUid == null) why = $"#{k} 대상 UID 없음 ({ch.Label})";
            else if (ch.Kind == ActionKind.UsePotion && (int?)h.PotionSlot == null) why = $"#{k} 포션 슬롯 없음 ({ch.Label})";
            else if (!keys.Add(((int)ch.Kind, (uint?)h.CardUid, (uint?)h.TargetUid, (int?)h.PotionSlot))) why = $"#{k} 행동 키 중복 ({ch.Label})";
        }
        if (why == null) st.CandEqual++;
        else fail($"{where}: 후보·핸들 불일치 — {why}");
    }

    public int AutoProbes;
    static MegaCrit.Sts2.Core.Models.RelicModel? _freeRelic;

    /// <summary>
    /// 자동 단계(Auto) 판정 탐침: 헤드리스가 결정으로 내지 않는 단계라 대조로는 안 잡히므로, 현재 결정의 객체로 문맥을 일부러 바꿔 넣고
    /// 키트가 Auto 로 답하는지 본다. Auto 포착은 결정 순번·접합부·반복 국면 추적에 영향이 없어야 한다(뒤이은 대조가 그것을 확인한다).
    ///   카드 선택: 최소 = 최대 = 선택지 수, 취소 불가 → SubmitSelection(Count = 선택지 수); 최대 0 → SubmitSelection(Count 0)
    ///   지도 결정 때: 보물 + 상자 닫힘 → OpenChest; 보물 + 유물 0개 → EmptyChest; 보물 + 부작용 없는 유물 1개 → TakeRelic(Slot 0, 그 유물)
    /// </summary>
    public void ProbeAuto(Kit kit, RunSession run, Decision d, string where)
    {
        void Want(object ctx, string kind, int? count, int? slot, object? target, string what)
        {
            AutoProbes++;
            dynamic? f = kit.Capture(ctx);
            string? why = f == null ? $"null ({kit.LastError})" : f.Auto == null ? "결정 프레임" : (string)f.Auto.Kind != kind ? $"Auto {(string)f.Auto.Kind}"
                : count != null && (int)f.Auto.Count != count ? $"Count {(int)f.Auto.Count}" : slot != null && (int?)f.Auto.Slot != slot ? $"Slot {(int?)f.Auto.Slot}"
                : target != null && !ReferenceEquals((object?)f.Auto.Target, target) ? "Target 다름" : null;
            if (why != null) Fail($"{where}: Auto 탐침 {what}: 기대 {kind}, 실제 {why}");
        }
        if (d.Kind == DecisionKind.CardSelect && run.Selector.Pending is { } pc)
        {
            int n = pc.Options.Count;
            KeyValuePair<string, object?>[] Ctx(int min, int max) => new KeyValuePair<string, object?>[]
            {
                new("SelectOptions", pc.Options), new("SelectMin", min), new("SelectMax", max), new("SelectCancelable", false),
                new("SelectMethod", pc.Info?.Method ?? "FromHand"),
            };
            Want(kit.NewContext("CardSelect", Ctx(n, n)), "SubmitSelection", n, null, null, $"전부 골라야 함({n}장)");
            Want(kit.NewContext("CardSelect", Ctx(0, 0)), "SubmitSelection", 0, null, null, "최대 0");
        }
        if (d.Kind == DecisionKind.Map)
        {
            Want(kit.NewContext("Treasure", new KeyValuePair<string, object?>[] { new("ChestOpened", false) }), "OpenChest", null, null, null, "상자 닫힘");
            Want(kit.NewContext("Treasure", new KeyValuePair<string, object?>[] { new("Relics", new List<MegaCrit.Sts2.Core.Models.RelicModel>()) }), "EmptyChest", null, null, null, "빈 상자");
            _freeRelic ??= MegaCrit.Sts2.Core.Models.ModelDb.GetById<MegaCrit.Sts2.Core.Models.RelicModel>(new MegaCrit.Sts2.Core.Models.ModelId("RELIC",
                File.ReadLines(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(Vocab.DefaultPath))!, "no_downside_relics.txt")).Select(l => l.Trim()).First(l => l.Length > 0 && !l.StartsWith('#'))));
            Want(kit.NewContext("Treasure", new KeyValuePair<string, object?>[] { new("Relics", new List<MegaCrit.Sts2.Core.Models.RelicModel> { _freeRelic }) }),
                "TakeRelic", null, 0, _freeRelic, "부작용 없는 유물 1개");
        }
    }

    /// <summary>B 는 참조가 같거나, 강화 미리보기 사본(호출마다 새로 만든다)이면 카드 ID·강화 수가 같아야 한다.</summary>
    static bool SameB(object? a, object? b) =>
        ReferenceEquals(a, b) || (a is CardModel x && b is CardModel y && x.Id == y.Id && x.CurrentUpgradeLevel == y.CurrentUpgradeLevel);

    /// <summary>golden_replay.py 의 pub_hash: 헤더 12·14 를 0 으로, 토큰 정수·특징 + 후보 정수·특징의 BLAKE2b-64.</summary>
    public static string PubHash(byte[] raw)
    {
        if (raw.Length < 136 || BitConverter.ToInt32(raw, 0) != 27) return "fmt!=27";
        int n = BitConverter.ToInt32(raw, 8), m = BitConverter.ToInt32(raw, 12);
        int oTp = 136 + n * 20 + n * 88, oCi = oTp + n * 8, oCf = oCi + m * 20;
        var buf = new byte[136 + (oTp - 136) + (oCf + m * 56 - oCi)];
        Array.Copy(raw, buf, 136);
        Array.Clear(buf, 48, 4); Array.Clear(buf, 56, 4);
        Array.Copy(raw, 136, buf, 136, oTp - 136);
        Array.Copy(raw, oCi, buf, 136 + (oTp - 136), oCf + m * 56 - oCi);
        return Convert.ToHexString(Blake2b.Hash(buf, 8)).ToLowerInvariant();
    }
}

/// <summary>BLAKE2b(RFC 7693), 키 없음. 골든 cs_hash(파이썬 hashlib.blake2b(digest_size=8))와 같은 값을 내려고 둔다.</summary>
static class Blake2b
{
    static readonly ulong[] IV =
    {
        0x6a09e667f3bcc908UL, 0xbb67ae8584caa73bUL, 0x3c6ef372fe94f82bUL, 0xa54ff53a5f1d36f1UL,
        0x510e527fade682d1UL, 0x9b05688c2b3e6c1fUL, 0x1f83d9abfb41bd6bUL, 0x5be0cd19137e2179UL,
    };

    static readonly byte[,] Sigma =
    {
        { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
        { 14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3 },
        { 11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4 },
        { 7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8 },
        { 9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13 },
        { 2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9 },
        { 12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11 },
        { 13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10 },
        { 6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5 },
        { 10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0 },
    };

    internal static byte[] Hash(ReadOnlySpan<byte> data, int outLen)
    {
        var h = (ulong[])IV.Clone();
        h[0] ^= 0x01010000UL ^ (ulong)outLen;
        var block = new byte[128];
        ulong t = 0;
        int off = 0;
        while (data.Length - off > 128)
        {
            t += 128;
            Compress(h, data.Slice(off, 128), t, last: false);
            off += 128;
        }
        int rest = data.Length - off;
        Array.Clear(block);
        data.Slice(off, rest).CopyTo(block);
        t += (ulong)rest;
        Compress(h, block, t, last: true);
        var outBytes = new byte[64];
        for (int i = 0; i < 8; i++) BitConverter.TryWriteBytes(outBytes.AsSpan(i * 8), h[i]);
        return outBytes[..outLen];
    }

    static void Compress(ulong[] h, ReadOnlySpan<byte> block, ulong t, bool last)
    {
        Span<ulong> m = stackalloc ulong[16];
        for (int i = 0; i < 16; i++) m[i] = BitConverter.ToUInt64(block.Slice(i * 8, 8));
        Span<ulong> v = stackalloc ulong[16];
        for (int i = 0; i < 8; i++) { v[i] = h[i]; v[i + 8] = IV[i]; }
        v[12] ^= t;
        if (last) v[14] = ~v[14];
        for (int r = 0; r < 12; r++)
        {
            int s = r % 10;
            G(v, 0, 4, 8, 12, m[Sigma[s, 0]], m[Sigma[s, 1]]);
            G(v, 1, 5, 9, 13, m[Sigma[s, 2]], m[Sigma[s, 3]]);
            G(v, 2, 6, 10, 14, m[Sigma[s, 4]], m[Sigma[s, 5]]);
            G(v, 3, 7, 11, 15, m[Sigma[s, 6]], m[Sigma[s, 7]]);
            G(v, 0, 5, 10, 15, m[Sigma[s, 8]], m[Sigma[s, 9]]);
            G(v, 1, 6, 11, 12, m[Sigma[s, 10]], m[Sigma[s, 11]]);
            G(v, 2, 7, 8, 13, m[Sigma[s, 12]], m[Sigma[s, 13]]);
            G(v, 3, 4, 9, 14, m[Sigma[s, 14]], m[Sigma[s, 15]]);
        }
        for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
    }

    static void G(Span<ulong> v, int a, int b, int c, int d, ulong x, ulong y)
    {
        v[a] = v[a] + v[b] + x; v[d] = ulong.RotateRight(v[d] ^ v[a], 32);
        v[c] = v[c] + v[d];     v[b] = ulong.RotateRight(v[b] ^ v[c], 24);
        v[a] = v[a] + v[b] + y; v[d] = ulong.RotateRight(v[d] ^ v[a], 16);
        v[c] = v[c] + v[d];     v[b] = ulong.RotateRight(v[b] ^ v[c], 63);
    }
}
