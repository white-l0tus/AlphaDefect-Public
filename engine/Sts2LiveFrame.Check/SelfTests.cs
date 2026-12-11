// 키트 자체 판정 로직의 결정적 자가 시험.
//
//   dotnet Sts2LiveFrame.Check.dll --budget-selftest     인코딩 시간 예산(EncodeBudget, 킬스위치) 시퀀스 시험
//   (무작위 런 모드에서는 Parity.ProbeAuto 가 자동 단계(Auto) 판정을 매 런 확인한다)

using System.Reflection;
using System.Runtime.Loader;

static class SelfTests
{
    /// <summary>
    /// EncodeBudget 을 리플렉션으로 만들어 합성 시간 열을 넣고 차단 시점을 단언한다. 게임·헤드리스가 필요 없다.
    /// G1(2026-12-07 실게임): 32프레임 p50 0.78 ms 뒤 33번째 GC 스파이크 30.8 ms 로 16.6 ms 단발 기준이 레인을 영구히 껐다.
    /// </summary>
    internal static int Budget(string kitDll)
    {
        var asm = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(kitDll));
        var optT = asm.GetType("Sts2LiveFrame.KitOptions", throwOnError: true)!;
        var budT = asm.GetType("Sts2LiveFrame.EncodeBudget", throwOnError: true)!;
        var observe = budT.GetMethod("Observe", BindingFlags.NonPublic | BindingFlags.Instance)!;
        int failures = 0;

        object Opts(params (string name, object value)[] set)
        {
            var o = Activator.CreateInstance(optT)!;
            foreach (var (n, v) in set) optT.GetProperty(n)!.SetValue(o, v);
            return o;
        }

        // 시간 열을 넣고 처음으로 kill 이 나온 1-기반 순번(없으면 0)과 경고 수를 돌려준다
        (int killAt, int warns) Feed(object opts, IEnumerable<(double ms, int kind)> seq)
        {
            var b = Activator.CreateInstance(budT, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance, null, new[] { opts }, null)!;
            int i = 0, warns = 0;
            foreach (var (ms, kind) in seq)
            {
                i++;
                var (_, warn, kill) = ((bool, string?, bool))observe.Invoke(b, new object[] { ms, kind })!;
                if (warn != null) warns++;
                if (kill) return (i, warns);
            }
            return (0, warns);
        }

        void Expect(string name, (int killAt, int warns) got, int killAt, int? warns = null)
        {
            bool ok = got.killAt == killAt && (warns == null || got.warns == warns);
            if (!ok) failures++;
            Console.WriteLine($"[budget] {(ok ? "ok  " : "FAIL")} {name}: 차단 순번 {got.killAt} (기대 {killAt}), 경고 {got.warns}{(warns != null ? $" (기대 {warns})" : "")}");
        }

        const int Combat = 1, CardSelect = 2, Map = 11;
        var g1 = Enumerable.Repeat((0.78, Combat), 32).Append((30.8, Combat)).Concat(Enumerable.Repeat((0.8, Combat), 20)).ToList();
        var defaults = Opts();
        Console.WriteLine($"[budget] 기본값: HardBudgetMs={optT.GetProperty("HardBudgetMs")!.GetValue(defaults)} HardBudgetStreak={optT.GetProperty("HardBudgetStreak")!.GetValue(defaults)} " +
                          $"WarmupCaptures={optT.GetProperty("WarmupCaptures")!.GetValue(defaults)} WarmupPerKind={optT.GetProperty("WarmupPerKind")!.GetValue(defaults)} SoftBudgetMs={optT.GetProperty("SoftBudgetMs")!.GetValue(defaults)}");

        // 1. G1 재현: 새 기본값에서는 단발 GC 스파이크가 경고 1건만 남기고 레인을 끄지 않는다
        Expect("G1 시퀀스(32×0.78, 30.8, 20×0.8) 새 기본값", Feed(defaults, g1), killAt: 0, warns: 1);
        // 2. 같은 시퀀스를 옛 설정(16.6 ms 단발, 예열 3)으로: 33번째에서 꺼졌다(G1 사고의 재현)
        Expect("G1 시퀀스 옛 설정(16.6 ms 단발, 예열 3, 종류별 예열 없음)",
            Feed(Opts(("HardBudgetMs", 16.6), ("HardBudgetStreak", 1), ("WarmupCaptures", 3), ("WarmupPerKind", false)), g1), killAt: 33);
        // 3. 50 ms 초과가 연속 3회면 세 번째에서 끈다(첫 포착은 초기 JIT 면제)
        Expect("예열 1 + 60 ms ×3", Feed(defaults, new[] { (5.0, Combat), (60.0, Combat), (60.0, Combat), (60.0, Combat) }), killAt: 4);
        // 4. 연속이 끊기면 끄지 않는다
        Expect("60, 60, 0.8, 60, 60", Feed(defaults, new[] { (1.0, Combat), (60.0, Combat), (60.0, Combat), (0.8, Combat), (60.0, Combat), (60.0, Combat) }), killAt: 0);
        // 5. 정확히 50.0 ms 는 초과가 아니다(> 50.0 만 센다)
        Expect("50.0 ms ×5", Feed(defaults, new[] { (1.0, Combat) }.Concat(Enumerable.Repeat((50.0, Combat), 5))), killAt: 0);
        // 6. 초기 JIT: 첫 포착이 아무리 느려도 면제
        Expect("첫 포착 900 ms", Feed(defaults, new[] { (900.0, Combat), (1.0, Combat) }), killAt: 0, warns: 1);
        // 7. 결정 종류별 첫 포착(새 인코더 경로 JIT)은 면제이고, 연속 횟수를 늘리지도 끊지도 않는다
        Expect("60, 60, [새 종류 첫 포착 600], 60 → 세 번째 60(5번째 포착)에서 차단",
            Feed(defaults, new[] { (1.0, Combat), (60.0, Combat), (60.0, Combat), (600.0, CardSelect), (60.0, Combat) }), killAt: 5);
        Expect("종류별 첫 포착 3연속(지도·선택·전투) 모두 느림", Feed(defaults, new[] { (300.0, Map), (300.0, CardSelect), (300.0, Combat) }), killAt: 0);
        // 8. HardBudgetMs 0 이면 끄지 않는다(대조기·서버용)
        Expect("HardBudgetMs=0, 1000 ms ×10", Feed(Opts(("HardBudgetMs", 0.0)), Enumerable.Repeat((1000.0, Combat), 10)), killAt: 0);

        Console.WriteLine(failures == 0 ? "[budget] 통과" : $"[budget] 실패 {failures}");
        return failures == 0 ? 0 : 1;
    }
}
