// 키트를 DLL 경로로 적재해 리플렉션으로 부른다(실게임 모드 FrameLane.cs 와 같은 방식).
// LiveContext 도 모드처럼 리플렉션으로 만든다: new LiveContext() + 공개 속성 SetValue. 이 대조기가 통과하면 같은 바인딩이 모드에서도 성립한다.

using System.Reflection;
using System.Runtime.Loader;

sealed class Kit
{
    readonly MethodInfo _capture;
    readonly Type _fk, _ctxType, _screenType;
    public readonly object CombatContext;
    public readonly dynamic Info;

    public Kit(string dll, string vocabDir, string? gameVersion, int? obsFormat, bool loopCut)
    {
        var asm = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(dll));
        _fk = asm.GetType("Sts2LiveFrame.FrameKit", throwOnError: true)!;
        var optT = asm.GetType("Sts2LiveFrame.KitOptions", throwOnError: true)!;
        var opts = Activator.CreateInstance(optT)!;
        optT.GetProperty("RunningGameVersion")!.SetValue(opts, gameVersion);
        optT.GetProperty("HardBudgetMs")!.SetValue(opts, 0.0);      // 이 서버의 시간은 실게임 PC 예산과 무관
        optT.GetProperty("ObsFormat")!.SetValue(opts, obsFormat);
        optT.GetProperty("LoopCut")!.SetValue(opts, loopCut);
        Info = _fk.GetMethod("Init")!.Invoke(null, new[] { vocabDir, opts })!;
        _capture = _fk.GetMethod("Capture")!;
        _ctxType = asm.GetType("Sts2LiveFrame.LiveContext", throwOnError: true)!;
        _screenType = asm.GetType("Sts2LiveFrame.LiveScreen", throwOnError: true)!;
        CombatContext = _ctxType.GetField("Combat")!.GetValue(null)!;
    }

    /// <summary>모드와 같은 방식으로 문맥을 만든다(화면 이름 + 속성 이름 → 값).</summary>
    public object NewContext(string screen, IEnumerable<KeyValuePair<string, object?>> props)
    {
        var ctx = Activator.CreateInstance(_ctxType)!;
        _ctxType.GetProperty("Screen")!.SetValue(ctx, Enum.Parse(_screenType, screen));
        foreach (var (name, value) in props)
        {
            var p = _ctxType.GetProperty(name) ?? throw new MissingMemberException("Sts2LiveFrame.LiveContext", name);
            p.SetValue(ctx, value);
        }
        return ctx;
    }

    public object? Capture(object ctx) => _capture.Invoke(null, new[] { ctx });
    public string? DisabledReason => (string?)_fk.GetProperty("DisabledReason")!.GetValue(null);
    public string? LastError => (string?)_fk.GetProperty("LastError")!.GetValue(null);
}
