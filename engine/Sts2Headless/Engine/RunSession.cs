using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

/// <summary>
/// 一局游戏的决策接口：GetDecision 给出当前决策点和全部合法候选，Choose / ChooseMany 执行后推进到下一个决策点。
/// 判断顺序：挂起的选择（选牌、卡牌奖励、卡包、奖励界面）优先，然后是战斗，最后按房间类型。
/// 房间里原本由界面节点完成的几步流程（开宝箱、离开商店、奖励界面的“继续”）在这里复刻，对应的界面代码见各方法注释。
/// </summary>
public sealed class RunSession : IDisposable
{
    public readonly AgentCardSelector Selector = new();
    readonly IDisposable _selectorScope;
    Task? _setup;      // 开局任务（卡住时留档用）
    string _origin = "";   // 这一局怎么开的（整局的种子，或单场战斗的完整开局参数），卡住时写进日志以便复现
    // 被放弃的会话里还挂着的选牌：等新局 CleanUp 把旧战斗取消后再取消它们（见 Begin）
    static readonly List<PendingCardChoice> _abandonedChoices = new();
    UiFlows? _uiFlows;

    // 当前房间内的进度。房间对象变了就重置。
    AbstractRoom? _room;
    bool _roomLeft;          // 商店、休息处：已选择离开
    bool _restChosen;        // 休息处：已成功选过一个选项
    bool _chestOpened;       // 宝箱：已开箱
    bool _relicDecided;      // 宝箱：已选遗物或跳过
    bool _shopInitialized;   // 商店：已做进店处理
    // 本房间内失败过的选项（休息处选项、商品）：失败不改变局面，重试结果相同，不再提供，否则策略可能一直重试
    readonly HashSet<object> _failed = new(ReferenceEqualityComparer.Instance);
    // 取消过选牌的房间：每个房间只给一次取消，之后的选牌必须选完，防止“点开选项—取消—再点开”来回打转
    AbstractRoom? _cancelRoom;

    // 执行出错的检查：动作返回的任务挂起时（等玩家选择），之后的续延出错没人看见；游戏的 RunSafely 等只记日志。
    // 两种情况都按卡住结束这一局，而不是让局面停在原地被反复重选
    readonly List<(Task Task, string Label)> _inflight = new();
    int _errorBase;

    public int Steps { get; private set; }

    /// <summary>
    /// 局面重复截断（2026-11-07，用户：“当第四次打出全局同样局面的时候结束回合……玩家的手牌、血量、防御状态都回到了原有的状态，而 BOSS 的血量、
    /// 防御状态也没有明显变化……我们的目的是为了防止像面对猎人杀手一样，被降到 0 伤害，导致永远打不死。或者面对瀑布巨兽最后那个无限血的情况……
    /// 其他的情况我们要允许无限的存在”）。reset 带 "loop_cut": true 时开（训练配置 loop_cut），不带时与原来完全相同。
    /// 同一个玩家回合里，每次给出出牌决策时记下局面：手牌（卡牌 ID 与升级次数的多重集合）、玩家生命、玩家格挡、活着的敌人数、药水栏；
    /// 同一局面再次出现、活着的敌人生命加格挡的合计与上一次出现时相比变化不到 max(1, 1%)、能量与星也都没有比上一次少时，这个局面的连续次数加 1，否则从 1 重新数。
    /// 连续到第 4 次时，这一步只给“结束回合”一个候选（引擎日志记一行 [loopcut]）。能把敌人打死的无限循环每圈都在掉敌人血，不受影响；
    /// 伤害被降到 0（猎人杀手的嫩弱、闪耀打击加不息陀螺）、对着瀑布巨兽爆发前 999,999,999 的血量打的循环会被截断。
    /// 第五版（2026-11-07，储君决策记录第 10 条补记；用户：“更改判断方式，这个地方4次以上，并且本回合预计不会受到伤害就结束”）：
    /// 格挡不再进局面，改为同能量、星一样比较——比上一次少了不算重复；只涨的照算（第 6,361 版评测一局同一回合连出近 2 万次粒子墙，
    /// 每次 +9 格挡、牌回到手里、能量与星都不花，格挡一直在涨，原来每次都算“局面变了”）。连续 4 次以上时：这一串里格挡一直没涨的照旧结束回合；
    /// 涨过的，只在现在结束回合预计不掉血（回合结束预演的最坏情况，Observation.EndTurnPreview 的 worstLoss）时才结束，还会掉血就让它接着加。
    /// </summary>
    public static bool LoopCut;
    readonly LoopCutTracker _loop = new();      // 判定本体与实机套件共用（DecisionRules.cs）
    readonly Queue<string> _lastLabels = new();     // 最近走过的几步（截断时写进日志，查是哪类动作在原地打转）

    bool LoopRepeated(PlayerCombatState pcs, ICombatState cs)
    {
        bool cut = _loop.Repeated(Me, pcs, cs, Steps);
        if (cut && _loop.Fresh) Console.Error.WriteLine($"[loopcut] 第 {pcs.TurnNumber} 回合局面第 {_loop.Run} 次重复（敌人生命加格挡 {_loop.FoesTotal:0}，玩家格挡 {_loop.Block}{(_loop.Grew ? "，格挡涨过、现在结束回合预计不掉血" : "")}），只给结束回合；"
                                               + $"手牌 {_loop.Sig}；最近几步 {string.Join(" / ", _lastLabels)}");
        return cut;
    }

    /// <summary>
    /// 跨回合无进展判输（2026-11-07，储君决策记录第 13 条；用户：“加上”）。reset 带 "stall_turns": N（N &gt; 0，训练配置 stall_turns）时开，不带时与原来完全相同。
    /// 第 4,437 版评测有 4 局剩一只弱小史莱姆（1–7 血、伤害挡得住）时，模型手里有攻击牌也只出防御、结束回合，拖了上千回合到 30 分钟上限；
    /// 局面重复截断只看同一回合里的重复，管不到这种一回合接一回合的拖延。
    /// 每个玩家回合第一次给出牌决策时，看上一次检查以来战斗历史里有没有敌人受到的生命伤害（DamageReceivedEntry 的 UnblockedDamage &gt; 0，
    /// 毒、反伤等也算）：有就从 0 重新数，没有就加 1；连续 N 个回合都没有时，按这场战斗输处理——CreatureCmd.Kill(玩家, force: true)
    /// （不让仙女瓶等救回来），整局照常以死亡结束（战斗模式同样算输），引擎日志记一行 [stallcut]。能打掉敌人血的长局、无限循环都不受影响。
    /// 第二版（2026-11-08，储君决策记录第 20 条；用户：“改，先验证”）：“有进展”从“敌人受到过生命伤害”改为“活着的敌人生命合计创了新低”。
    /// 第 28,827 版评测一局（种子 3RSFC8YX2P）对瀑布巨兽打到没有伤害手段，靠 3 层荆棘每 5 回合反伤 12、巨兽每 5 回合吸血回 15，
    /// 几乎每回合都有生命伤害，原来的计数一直清零，玩家靠延续把格挡叠到十几万，拖了约 4,900 回合到 20,000 步上限。
    /// 现在：每回合检查时活着的敌人生命合计低于这一串以来的最低点，或有敌人死了，就从 0 重新数（最低点改为当前合计）；
    /// 有敌人新出现、复活或最大生命变了（召唤、换阶段，如瀑布巨兽爆发前设成 999,999,999）只把最低点改为当前合计，不算进展。
    /// </summary>
    public static int StallTurns;
    object? _stallCombat;
    int _stallTurn = -1, _stallRun;
    long _stallMin;
    Dictionary<Creature, int> _stallFoes = new(ReferenceEqualityComparer.Instance);    // 上次检查时活着的敌人 → 最大生命

    /// <summary>这一回合是不是该判输（每回合只在第一次给出牌决策时计数一次）。</summary>
    bool Stalled(PlayerCombatState pcs, ICombatState cs)
    {
        var foes = cs.Creatures.Where(c => !c.IsPlayer && c.Side != Me.Creature.Side && c.IsAlive).ToList();
        long total = foes.Sum(c => (long)c.CurrentHp);
        if (!ReferenceEquals(cs, _stallCombat))
        {
            _stallCombat = cs; _stallTurn = pcs.TurnNumber; _stallRun = 0; _stallMin = total;
            _stallFoes = MaxHpByFoe(foes);
            return false;
        }
        if (pcs.TurnNumber == _stallTurn) return false;
        _stallTurn = pcs.TurnNumber;
        var now = MaxHpByFoe(foes);
        bool died = _stallFoes.Keys.Any(c => !now.ContainsKey(c));
        bool reshaped = now.Any(kv => !_stallFoes.TryGetValue(kv.Key, out int m) || m != kv.Value);
        if (died || total < _stallMin) { _stallRun = 0; _stallMin = total; }
        else { _stallRun++; if (reshaped) _stallMin = total; }
        _stallFoes = now;
        return _stallRun >= StallTurns;
    }

    static Dictionary<Creature, int> MaxHpByFoe(IEnumerable<Creature> foes)
    {
        var d = new Dictionary<Creature, int>(ReferenceEqualityComparer.Instance);
        foreach (var c in foes) d[c] = c.MaxHp;
        return d;
    }

    // v0.113.0 起选牌器挂在每局的 RunManager.CardSelectorStack 上（每个玩家一个栈），原来的全局 CardSelectCmd.PushSelector 没了；
    // 照游戏 AutoSlayer 的做法用静态的 SetTestSelector：玩家的栈为空时用它，游戏自己压的（低语耳环自动打牌）照旧在上面
    RunSession() => _selectorScope = MegaCrit.Sts2.Core.CardSelection.CardSelectorStack.SetTestSelector(Selector);

    /// <summary>战斗模式：只打一场，战斗结束即结束。</summary>
    public bool CombatOnly { get; private set; }

    /// <summary>战斗模式的连打（CombatSpec.NextEncounter）：这一场打赢后还要接着打的遭遇，开打后清空；Stage 为已经开打的第几场（0 起）。</summary>
    string? _nextEncounter;
    public int Stage { get => Observation.Stage; private set => Observation.Stage = value; }

    /// <summary>遭遇的词表 ID（练习规格里的遭遇可带可不带 ENCOUNTER. 前缀）。</summary>
    static int EncounterId(string? e) => string.IsNullOrEmpty(e) ? 0 : Vocab.Id("ENCOUNTER." + e.Replace("ENCOUNTER.", ""));

    public static RunSession Start(string characterId, int ascension, string seed)
    {
        Observation.Stage = 0; Observation.BossPrev = Observation.BossNext = 0;
        var s = Begin(() => HeadlessRun.StartNew(characterId, ascension, seed), combatOnly: false);
        s._origin = $"整局 {characterId} 进阶 {ascension} 种子 {seed}";
        return s;
    }

    /// <summary>从开幕快照开整局（中途开局，见 ActStart）。</summary>
    public static RunSession StartFromAct(string characterId, int ascension, string seed, ActStartSnapshot a)
    {
        Observation.Stage = 0; Observation.BossPrev = Observation.BossNext = 0;
        var s = Begin(() => ActStart.Start(characterId, ascension, seed, a), combatOnly: false);
        s._origin = $"中途开局（第 {a.Act + 1} 幕）{characterId} 进阶 {ascension} 种子 {seed}";
        return s;
    }

    public static RunSession StartCombat(CombatSpec spec)
    {
        var s = Begin(() => CombatSetup.Start(spec), combatOnly: true);
        s._nextEncounter = string.IsNullOrEmpty(spec.NextEncounter) ? null : spec.NextEncounter;
        s.Stage = 0;
        Observation.BossPrev = EncounterId(spec.PrevEncounter); Observation.BossNext = EncounterId(s._nextEncounter);
        s._origin = "单场战斗 " + System.Text.Json.JsonSerializer.Serialize(spec, new System.Text.Json.JsonSerializerOptions { PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.SnakeCaseLower });
        return s;
    }

    static RunSession Begin(Func<Task> setup, bool combatOnly)
    {
        if (RunManager.Instance.IsInProgress)
        {
            RunManager.Instance.CleanUp();
            // 上一局的战斗如果打到一半就被重新开局，CleanUp 会取消它的令牌，被取消的续延还排在泵里；
            // 先执行掉再开新局，否则它们会在新战斗开始之后才跑（2026-10-26 核查卡住时加）
            Pump.Instance.RunUntilIdle();
        }
        // 旧战斗停在选牌上（例如赌博筹码在回合开始时让玩家弃牌）时，它的回合循环一直等这次选牌，被取消也不会结束，
        // 下一场开战要先等它 10 秒。旧战斗的令牌已经取消，这时再取消选牌，回合循环就按“战斗已拆除”正常退出（2026-10-26）
        if (_abandonedChoices.Count > 0)
        {
            foreach (var p in _abandonedChoices) p.Tcs.TrySetCanceled();
            _abandonedChoices.Clear();
            Pump.Instance.RunUntilIdle();
        }
        ResetActionExecutor();
        RewardsFlow.Install();
        RewardsFlow.Reset();
        FakeScreens.Reset();
        EventOptionTracker.Pending = null;
        AgentCardSelector.NextMinSelect = null;
        GameShim.LastRunVictory = null;
        var session = new RunSession { CombatOnly = combatOnly };
        try
        {
            int errors0 = GodotShim.ErrorTotal;
            var t = Pump.Instance.Start(setup);
            if (t.IsFaulted) throw t.Exception!;
            if (GodotShim.ErrorTotal != errors0)
                Console.Error.WriteLine($"[setup] 开局时游戏报错 {GodotShim.ErrorTotal - errors0} 条，最后一条：{GodotShim.LastError}");
            session._setup = t;
            if (!t.IsCompleted)
                Console.Error.WriteLine($"[setup] 开局任务没有完成（{t.Status}），战斗进行中 {CombatManager.Instance.IsInProgress}，正在开始 {CombatManager.Instance.IsStarting}");
            if (combatOnly && !CombatManager.Instance.IsInProgress)
            {
                var st = RunManager.Instance.DebugOnlyGetState();
                Console.Error.WriteLine($"[setup] 开局后战斗没有在进行：房间 {st?.CurrentRoom?.GetType().Name}，"
                    + $"房间里的敌人 {(st?.CurrentRoom as MegaCrit.Sts2.Core.Rooms.CombatRoom)?.CombatState?.Enemies?.Count() ?? -1}，玩家血量 {st?.Players[0].Creature.CurrentHp}，"
                    + $"正在开始 {CombatManager.Instance.IsStarting}，动作执行器 运行 {RunManager.Instance.ActionExecutor.IsRunning} 暂停 {RunManager.Instance.ActionExecutor.IsPaused} "
                    + $"当前动作 {RunManager.Instance.ActionExecutor.CurrentlyRunningAction?.GetType().Name}");
            }
            RunManager.Instance.RestSiteSynchronizer.AfterPlayerOptionChosen += session.OnRestOptionChosen;
            session._uiFlows = new UiFlows();
            session._errorBase = GodotShim.ErrorTotal;
            return session;
        }
        catch
        {
            session.Dispose();   // 构造时压入的选牌器要弹出，否则留在栈上
            throw;
        }
    }

    /// <summary>
    /// 动作执行器跨局复用，CleanUp 不重置它。战斗打到一半被重新开局时，它的执行循环被取消，游戏把“动作全部执行完”的任务标成出错
    /// （ActionExecutor.ExecuteActions：“should never be canceled”）并留在执行器里，暂停标志也可能留着；下一局开战时
    /// CombatManager.StartCombatInternal 第一步就等这个任务，拿到出错后整个开战流程被 TaskHelper.RunSafely 吞掉，
    /// 战斗停在“正在开始”。本机核对：单个引擎连续放弃约 19 场战斗后，之后每场都开不起来，被当成战斗结束、记为胜利。
    /// 新开局前把已结束的残留任务清掉、暂停解除（新建的执行器就是这个状态），并写日志留档（2026-10-26）。
    /// </summary>
    static void ResetActionExecutor()
    {
        var ex = RunManager.Instance.ActionExecutor;
        if (ex == null) return;
        var f = HarmonyLib.AccessTools.Field(typeof(MegaCrit.Sts2.Core.GameActions.ActionExecutor), "_queueTaskCompletionSource");
        string? note = null;
        if (f.GetValue(ex) is TaskCompletionSource<bool> tcs && tcs.Task.IsCompleted)
        {
            if (tcs.Task.IsFaulted) note = "清掉出错的“动作执行完”任务";
            f.SetValue(ex, null);
        }
        if (ex.IsPaused && !ex.IsRunning) { ex.Unpause(); note = (note == null ? "" : note + "，") + "解除暂停"; }
        if (note != null) Console.Error.WriteLine($"[reset] 动作执行器有上一局的残留：{note}");

        // 上一场战斗的回合循环被取消后偶尔停在某个不认取消令牌的等待上，永远不结束；下一场开战会先等它 10 秒，超时才继续。
        // 不等它：把记着它的字段清掉，并把它停在哪里写进日志留档
        var lf = HarmonyLib.AccessTools.Field(typeof(CombatManager), "_turnLoopTask");
        if (lf.GetValue(CombatManager.Instance) is Task loop && !loop.IsCompleted)
        {
            Console.Error.WriteLine($"[reset] 上一场战斗的回合循环没有结束，不再等它；停在：{AwaitChain(loop)}");
            lf.SetValue(CombatManager.Instance, null);
        }
    }

    /// <summary>沿 async 状态机的等待对象往下找，列出一个未完成任务当前停在哪些 async 方法里（只用于卡住日志）。</summary>
    static string AwaitChain(Task? t)
    {
        var parts = new List<string>();
        for (int depth = 0; t != null && !t.IsCompleted && depth < 20; depth++)
        {
            var sm = t.GetType().GetField("StateMachine")?.GetValue(t);
            if (sm == null)
            {
                // Task.WaitAsync、WhenAny 之类的包装：里面的原任务在 _task、_task1、_task2 字段
                // （WhenAny 的两个任务里优先跟 async 方法那个，另一个通常是“暂停”信号）
                var inners = new[] { "_task", "_task1", "_task2" }
                    .Select(n => t.GetType().GetField(n, System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?.GetValue(t) as Task)
                    .Where(it => it is { IsCompleted: false }).ToList();
                var inner = inners.FirstOrDefault(it => it!.GetType().GetField("StateMachine") != null) ?? inners.FirstOrDefault();
                parts.Add(t.GetType().Name.Split('`')[0]);
                t = inner;
                continue;
            }
            var smt = sm.GetType();
            var state = smt.GetField("<>1__state")?.GetValue(sm);
            parts.Add($"{smt.DeclaringType?.Name}.{smt.Name}#{state}");
            Task? next = null;
            foreach (var f in smt.GetFields(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance))
            {
                if (!f.Name.StartsWith("<>u__")) continue;
                var aw = f.GetValue(sm);
                if (aw == null) continue;
                var tf = aw.GetType().GetField("m_task", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                      ?? aw.GetType().GetField("_task", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                if (tf?.GetValue(aw) is Task at && !at.IsCompleted) { next = at; break; }
                if (aw is not Task && tf == null && aw.GetType().Name is var n && !n.StartsWith("TaskAwaiter") && !n.StartsWith("Configured"))
                    parts.Add($"[{n}]");
            }
            t = next;
        }
        return string.Join(" → ", parts);
    }

    public void Dispose()
    {
        RunManager.Instance.RestSiteSynchronizer.AfterPlayerOptionChosen -= OnRestOptionChosen;
        _uiFlows?.Dispose();
        _selectorScope.Dispose();
        if (Selector.Pending is { } p) _abandonedChoices.Add(p);
    }

    void OnRestOptionChosen(MegaCrit.Sts2.Core.Entities.RestSite.RestSiteOption option, bool success, ulong __)
    {
        if (success) _restChosen = true;
        else _failed.Add(option);
    }

    public static RunState State => RunManager.Instance.DebugOnlyGetState()!;
    static Player Me => State.Players[0];

    public bool IsOver => State.IsGameOver || (CombatOnly && !CombatManager.Instance.IsInProgress);
    /// <summary>整局模式：通关；战斗模式：赢下这场战斗。战斗模式里限时假人（BattlewornDummyEventEncounter）到时间逃走不算赢：
    /// 战斗也结束了、玩家也活着，但事件的目标没达成，游戏走失败分支（第十三份外部评审，决策记录 206）。别的遭遇里敌人逃走不在此列</summary>
    public bool IsVictory => CombatOnly ? IsOver && !Me.Creature.IsDead && !DummyTimedOut() : State.IsGameOver && GameShim.LastRunVictory == true;

    static bool DummyTimedOut()
    {
        try { return State.CurrentRoom is CombatRoom { Encounter: MegaCrit.Sts2.Core.Models.Encounters.BattlewornDummyEventEncounter { RanOutOfTime: true } }; }
        catch { return false; }
    }

    // ---------------------------------------------------------------- 决策

    public Decision GetDecision()
    {
        var d = GetDecisionOnce();
        // 战斗中但还没到出牌阶段：游戏有续延是从别的线程（线程池上的异步加载等）投回来的，机器繁忙时会晚到，
        // 泵暂时是空的。原来立刻判卡住，开局就卡的局被采集端直接丢掉（租用机上每分钟约 21 次，并发开快照战斗时本机高达九成）。
        // 现在等它们到齐，最多 10 秒；等了 0.1 秒以上或者等到超时，都写到标准错误（引擎日志）里留档（2026-10-26）。
        if (d.Kind == DecisionKind.Stuck && d.Context.StartsWith("战斗中但不在出牌阶段"))
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            int posts0 = Pump.Instance.ForeignPosts;
            while (d.Kind == DecisionKind.Stuck && d.Context.StartsWith("战斗中但不在出牌阶段") && sw.ElapsedMilliseconds < 10_000)
            {
                Thread.Sleep(sw.ElapsedMilliseconds < 50 ? 0 : 2);
                d = GetDecisionOnce();
            }
            if (sw.ElapsedMilliseconds >= 100 || d.Kind == DecisionKind.Stuck)
                Console.Error.WriteLine($"[wait] 等出牌阶段 {sw.ElapsedMilliseconds} ms，外线程续延 {Pump.Instance.ForeignPosts - posts0} 条，结果 {d.Kind}（{d.Context}）；"
                    + $"开局任务 {_setup?.Status}{(_setup?.Exception is { } ex ? " " + ex.GetBaseException().Message : "")}，战斗进行中 {CombatManager.Instance.IsInProgress}，"
                    + $"正在开始 {CombatManager.Instance.IsStarting}，敌方回合已开始 {CombatManager.Instance.IsEnemyTurnStarted}，进行中的动作 {_inflight.Count}"
                    + (d.Kind == DecisionKind.Stuck ? StuckDetail() : ""));
        }
        return d;
    }

    /// <summary>卡住时补充的现场：回合循环停在哪里、遭遇与回合数、楼层、这一局怎么开的。</summary>
    string StuckDetail()
    {
        var loop = HarmonyLib.AccessTools.Field(typeof(CombatManager), "_turnLoopTask").GetValue(CombatManager.Instance) as Task;
        var cs = Me.Creature.CombatState;
        var loopState = loop == null ? "无" : loop.IsFaulted ? $"已出错（{loop.Exception!.GetBaseException()}）" : loop.Status.ToString();
        return $"；回合循环 {loopState}，停在：{AwaitChain(loop)}；遭遇 {cs?.Encounter?.Id.Entry}，第 {Me.PlayerCombatState?.TurnNumber} 回合，"
            + $"第 {State.CurrentActIndex + 1} 幕第 {State.TotalFloor} 层；{_origin}";
    }

    Decision GetDecisionOnce()
    {
        Pump.Instance.RunUntilIdle();
        var s = State;
        if (Fault() is { } why) return new Decision(DecisionKind.Stuck) { Context = why };
        // 只打一场战斗的模式：战斗没开起来（停在“正在开始”）时不能当成战斗结束、记为胜利
        if (CombatOnly && !CombatManager.Instance.IsInProgress && CombatManager.Instance.IsStarting)
            return new Decision(DecisionKind.Stuck) { Context = "战斗中但不在出牌阶段（战斗停在正在开始）" };
        // 连打：这一场打赢了、还有下一场，就带着当前的玩家状态进下一场（不领这场的奖励）
        // 血量为 0 但还没判死（同归于尽、结算还没跑完）时不算打赢
        if (CombatOnly && _nextEncounter != null && !CombatManager.Instance.IsInProgress && !Me.Creature.IsDead && Me.Creature.CurrentHp > 0 && !s.IsGameOver)
        {
            var enc = ModelDb.GetById<EncounterModel>(new ModelId("ENCOUNTER", _nextEncounter.Replace("ENCOUNTER.", "")));
            _nextEncounter = null; Stage++;
            // 版本 15：第二场的头部 16 为刚打赢的第一场，17 为这一场
            Observation.BossPrev = s.CurrentRoom is CombatRoom { RoomType: RoomType.Boss } br0 ? Vocab.Id(br0.Encounter) : 0; Observation.BossNext = 0;
            RewardsFlow.Reset(); FakeScreens.Reset();
            var t = Pump.Instance.Start(() => RunManager.Instance.EnterRoomDebug(enc.RoomType, model: enc.ToMutable(), showTransition: false));
            Pump.Instance.RunUntilIdle();
            if (t.IsFaulted) return new Decision(DecisionKind.Stuck) { Context = "连打的下一场开不起来：" + t.Exception!.GetBaseException().Message };
            // 下一场一开打就结束（带着很少的血进场、开场就被打死）照常按结束处理；只有既没在打、又没结束才算卡住
            if (!CombatManager.Instance.IsInProgress && !IsOver)
                return new Decision(DecisionKind.Stuck) { Context = $"连打的下一场开打后战斗没有在进行（任务 {t.Status}，正在开始 {CombatManager.Instance.IsStarting}，"
                    + $"房间 {State.CurrentRoom?.GetType().Name}，玩家血量 {Me.Creature.CurrentHp}，已死 {Me.Creature.IsDead}，结束 {State.IsGameOver}）" };
            return GetDecisionOnce();
        }
        if (IsOver) return new Decision(DecisionKind.GameOver) { Context = IsVictory ? "胜利" : "失败" };

        if (Selector.Pending is { } pc) return CardSelectDecision(pc);
        if (FakeScreens.CardReward is { } cr) return CardRewardDecision(cr);
        if (FakeScreens.Bundle is { } b) return BundleDecision(b);
        if (RewardsFlow.Pending is { } pr) return RewardsDecision(pr);
        if (FakeScreens.CrystalSphere is { IsFinished: false } cs) return CrystalSphereDecision(cs);
        if (CombatManager.Instance.IsInProgress) return CombatDecision();

        if (!ReferenceEquals(s.CurrentRoom, _room))
        {
            _room = s.CurrentRoom;
            _roomLeft = _restChosen = _chestOpened = _relicDecided = _shopInitialized = false;
            _failed.Clear();
        }
        return s.CurrentRoom switch
        {
            // 假商人的买卖全在界面节点里（NFakeMerchant），事件本身没有选项、一开始就是结束状态
            EventRoom { CanonicalEvent: FakeMerchant } when !_roomLeft && RunManager.Instance.EventSynchronizer.GetLocalEvent() is FakeMerchant { StartedFight: false } fm
                => FakeMerchantDecision(fm),
            EventRoom when RunManager.Instance.EventSynchronizer.GetLocalEvent() is { IsFinished: false } ev => EventDecision(ev),
            RestSiteRoom when RestDecision() is { } d => d,
            MerchantRoom m when !_roomLeft => ShopDecision(m),
            TreasureRoom t when TreasureDecision(t) is { } d => d,
            _ => MapDecision(),
        };
    }

    public void Choose(Decision d, int index)
    {
        Steps++;
        if (LoopCut || StallTurns > 0) { _lastLabels.Enqueue($"{d.Kind}:{d.Choices[index].Label}"); while (_lastLabels.Count > 8) _lastLabels.Dequeue(); }
        var t = Pump.Instance.Start(d.Choices[index].Run);
        if (t.IsFaulted) throw new InvalidOperationException($"执行“{d.Choices[index].Label}”出错", t.Exception);
        if (!t.IsCompleted) _inflight.Add((t, d.Choices[index].Label));
        AfterChoice();
    }

    /// <summary>
    /// 跳过稳赢的战斗（reports/跳过稳赢战斗方案.md）：整局里战斗的顶层出牌决策时，杀光敌人，让游戏照常走胜利流程
    /// （战斗结束时触发的效果、奖励界面都不变）；等这些跑完，再把血量设成给定值（截在 1 到最大生命之间），
    /// 按 ID 各去掉一瓶给定的药水（走游戏的丢弃动作）。血量放到最后设：训练标签量的就是战斗结束后第一帧的血量，已含战斗结束时的回血等效果。
    /// 杀敌时触发的死亡效果照常发生；死后分裂、召唤的敌人循环杀到没有为止（至多 8 轮）。只用于整局模式，不改其他请求的行为。
    /// </summary>
    public void Resolve(Decision d, int hp, List<string> potionIds)
    {
        if (CombatOnly) throw new InvalidOperationException("resolve 只用于整局模式");
        if (d.Kind != DecisionKind.Combat || !CombatManager.Instance.IsInProgress || Selector.Pending != null)
            throw new InvalidOperationException($"resolve 只能在战斗的顶层出牌决策时用（当前 {d.Kind}，战斗中 {CombatManager.Instance.IsInProgress}）");
        Steps++;
        for (int round = 0; round < 8 && CombatManager.Instance.IsInProgress; round++)
        {
            var cs = Me.Creature.CombatState;
            var foes = cs == null ? new List<Creature>() : cs.Creatures.Where(c => !c.IsPlayer && c.Side != Me.Creature.Side && c.IsAlive).ToList();
            foreach (var f in foes)
            {
                if (!f.IsAlive || !CombatManager.Instance.IsInProgress) continue;
                var kill = Pump.Instance.Start(() => CreatureCmd.Kill(f, force: true));
                Pump.Instance.RunUntilIdle();
                if (kill.IsFaulted) throw new InvalidOperationException("resolve 杀敌时出错：" + kill.Exception!.GetBaseException().Message);
            }
            // CreatureCmd.Kill(force: true) 不检查胜负（游戏里另有 KillWithoutCheckingWinCondition 一路），补一次胜负检查，同开发控制台的伤害命令
            var win = Pump.Instance.Start(() => CombatManager.Instance.CheckWinCondition());
            Pump.Instance.RunUntilIdle();
            if (win.IsFaulted) throw new InvalidOperationException("resolve 检查胜负时出错：" + win.Exception!.GetBaseException().Message);
        }
        if (CombatManager.Instance.IsInProgress) throw new InvalidOperationException("resolve 杀了 8 轮敌人，战斗仍未结束");
        AfterChoice();
        if (Me.Creature.IsDead || State.IsGameOver) return;     // 死亡效果把玩家打死了：照常按结束处理
        Me.Creature.SetCurrentHpInternal(Math.Clamp(hp, 1, Me.Creature.MaxHp));
        foreach (string raw in potionIds)
        {
            string id = raw.StartsWith("POTION.") ? raw["POTION.".Length..] : raw;
            var slots = Me.PotionSlots;
            int idx = -1;
            for (int i = 0; i < slots.Count; i++)
                if (slots[i] is { } p && p.Id.Entry == id) { idx = i; break; }
            if (idx < 0) continue;      // 战斗结束时的效果已经把这瓶用掉或换掉了
            uint slot = (uint)idx;
            RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new DiscardPotionGameAction(Me, slot, false));
            Pump.Instance.RunUntilIdle();
        }
    }

    string? Fault()
    {
        _inflight.RemoveAll(x => x.Task.IsCompletedSuccessfully);
        foreach (var (t, label) in _inflight)
            if (t.IsFaulted) return $"执行“{label}”出错：{t.Exception!.GetBaseException().Message}";
        if (GodotShim.ErrorTotal != _errorBase) return "游戏报错：" + GodotShim.LastError;
        return null;
    }

    /// <summary>终结奖励界面离开后，执行界面上“继续”按钮的逻辑（NRewardsScreen.OnProceedButtonPressed）。</summary>
    void AfterChoice()
    {
        Pump.Instance.RunUntilIdle();
        if (RewardsFlow.TerminalProceedRoom is not { } room) return;
        RewardsFlow.TerminalProceedRoom = null;
        var s = State;
        var t = Pump.Instance.Start(async () =>
        {
            if (room.RoomType == RoomType.Boss || room.IsVictoryRoom)
            {
                if (s.Map.SecondBossMapPoint != null && s.CurrentMapCoord == s.Map.BossMapPoint.coord)
                    await RunManager.Instance.ProceedFromTerminalRewardsScreenAsync();
                else
                    RunManager.Instance.ActChangeSynchronizer.SetLocalPlayerReady();
            }
            else await RunManager.Instance.ProceedFromTerminalRewardsScreenAsync();
        });
        if (t.IsFaulted) throw t.Exception!;
    }

    // ---------------------------------------------------------------- 各类决策

    // 选牌界面拆成逐张选：_selecting 是当前界面，_selected 是已选下标
    PendingCardChoice? _selecting;
    readonly List<int> _selected = new();
    /// <summary>观测用：当前选牌界面与已选的下标。</summary>
    internal PendingCardChoice? Selecting => _selecting;
    internal IReadOnlyList<int> SelectedIndices => _selected;
    /// <summary>核对用（实机套件的 L1-b 对照，Sts2LiveFrame.Check）：这个房间已经取消过一次选牌（LiveContext.SelectCancelUsed）。</summary>
    internal bool SelectCancelUsedHere => ReferenceEquals(_cancelRoom, State.CurrentRoom);
    /// <summary>核对用：本房间内执行失败过的选项（LiveContext.ShopFailed）。</summary>
    internal IReadOnlyCollection<object> FailedInRoom => _failed;

    Decision CardSelectDecision(PendingCardChoice pc)
    {
        if (!ReferenceEquals(pc, _selecting)) { _selecting = pc; _selected.Clear(); }
        var r = DecisionRules.CardSelect(pc, _selected, cancelUsedHere: ReferenceEquals(_cancelRoom, State.CurrentRoom));
        // 没得选（上限为 0，或必须全选且不能取消）时直接提交，不占一个决策
        if (r.Auto is { Kind: AutoKind.SubmitSelection } auto)
        {
            pc.Resolve(Enumerable.Range(0, auto.Count).ToList());
            return GetDecision();
        }
        int max = DecisionRules.SelectBounds(pc).max;
        return DecisionRules.Bind(r.Decision!, ch => ch.Kind switch
        {
            ActionKind.SelectCard => DecisionRules.Act(() =>
            {
                _selected.Add(ch.Slot);
                if (_selected.Count >= max) pc.Resolve(_selected.ToList());
            }),
            ActionKind.ConfirmSelection => DecisionRules.Act(() => pc.Resolve(_selected.ToList())),
            // 关闭按钮（如锻造、删牌界面）：返回空集，调用方按“没选”处理
            ActionKind.Leave => DecisionRules.Act(() => { _cancelRoom = State.CurrentRoom; pc.Resolve(Array.Empty<int>()); }),
            _ => throw Unbound(ch),
        });
    }

    static InvalidOperationException Unbound(Choice ch) => new($"RunSession：候选“{ch.Label}”（{ch.Kind}）没有执行方式");

    /// <summary>丢药水、用药水（战斗中与战斗外共用）。</summary>
    static Func<Task>? PotionRun(Choice ch) => ch.Kind switch
    {
        ActionKind.UsePotion => DecisionRules.Act(() => ((PotionModel)ch.A!).EnqueueManualUse((Creature?)ch.B)),
        ActionKind.DiscardPotion => DecisionRules.Act(() => RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
            new DiscardPotionGameAction(Me, (uint)ch.Slot, CombatManager.Instance.IsInProgress))),
        _ => null,
    };

    static Decision CardRewardDecision(PendingCardReward cr)
    {
        var d = DecisionRules.CardReward(cr.Cards.Select(c => c.Card).ToList(), cr.Alternatives, RewardsFlow.ActiveSet, RewardsFlow.ActiveAttempted, RewardsFlow.ActiveChoice);
        return DecisionRules.Bind(d, ch => ch.Kind is ActionKind.PickCardReward or ActionKind.CardRewardAlt ? DecisionRules.Act(() => cr.Resolve(ch.Slot)) : throw Unbound(ch));
    }

    static Decision BundleDecision(PendingBundle b) =>
        DecisionRules.Bind(DecisionRules.Bundle(b.Bundles), ch => ch.Kind == ActionKind.PickBundle ? DecisionRules.Act(() => b.Resolve(ch.Slot)) : throw Unbound(ch));

    /// <summary>Crystal Sphere：每次占卜选工具和格子（NCrystalSphereScreen 的 SetTool + CellClicked）。小工具揭开一格，大工具揭开 3×3。</summary>
    static Decision CrystalSphereDecision(MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame m) =>
        DecisionRules.Bind(DecisionRules.CrystalSphere(m), ch =>
        {
            if (ch.Kind != ActionKind.MinigameCell) throw Unbound(ch);
            var cell = (MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereCell)ch.Ref!;
            var tool = ch.F2 == 0 ? MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame.CrystalSphereToolType.Small
                                  : MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame.CrystalSphereToolType.Big;
            return () => { m.SetTool(tool); return m.CellClicked(cell); };
        });

    static Decision RewardsDecision(PendingRewards pr) =>
        DecisionRules.Bind(DecisionRules.Rewards(pr, Me), ch => PotionRun(ch) ?? ch.Kind switch
        {
            ActionKind.TakeReward => DecisionRules.Act(() => pr.Take((Reward)ch.A!)),
            ActionKind.Leave => DecisionRules.Act(pr.Proceed),
            _ => throw Unbound(ch),
        });

    Decision CombatDecision()
    {
        var pcs = Me.PlayerCombatState;
        if (pcs == null || pcs.Phase != PlayerTurnPhase.Play) return new Decision(DecisionKind.Stuck) { Context = $"战斗中但不在出牌阶段（{pcs?.Phase}）" };
        var cs = Me.Creature.CombatState!;
        if (StallTurns > 0 && Stalled(pcs, cs))
        {
            var foes = cs.Creatures.Where(c => !c.IsPlayer && c.Side != Me.Creature.Side && c.IsAlive).Select(c => $"{c.Monster?.Id.Entry} {c.CurrentHp}/{c.MaxHp}+{c.Block}");
            Console.Error.WriteLine($"[stallcut] 第 {pcs.TurnNumber} 回合：连续 {_stallRun} 个回合敌人生命合计没有创新低（最低 {_stallMin}），判这场战斗输；遭遇 {cs.Encounter?.Id.Entry}，"
                + $"第 {State.CurrentActIndex + 1} 幕第 {State.TotalFloor} 层，玩家 {Me.Creature.CurrentHp}/{Me.Creature.MaxHp}，敌人 {string.Join("、", foes)}；手牌 "
                + string.Join(",", pcs.Hand.Cards.Select(c => c.Id.Entry)) + $"；最近几步 {string.Join(" / ", _lastLabels)}");
            var kill = Pump.Instance.Start(() => CreatureCmd.Kill(Me.Creature, force: true));
            Pump.Instance.RunUntilIdle();
            if (kill.IsFaulted) return new Decision(DecisionKind.Stuck) { Context = "跨回合无进展判输时出错：" + kill.Exception!.GetBaseException().Message };
            if (IsOver) return new Decision(DecisionKind.GameOver) { Context = "失败（跨回合无进展）" };
            Console.Error.WriteLine($"[stallcut] 判输后战斗仍未结束（玩家已死 {Me.Creature.IsDead}，结束 {State.IsGameOver}），照常继续");
        }
        int turn = pcs.TurnNumber;
        var d = DecisionRules.Bind(DecisionRules.Combat(Me), ch => PotionRun(ch) ?? ch.Kind switch
        {
            ActionKind.PlayCard => DecisionRules.Act(() => ((CardModel)ch.A!).TryManualPlay((Creature?)ch.B)),
            ActionKind.EndTurn => DecisionRules.Act(() => RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new EndPlayerTurnAction(Me, turn))),
            _ => throw Unbound(ch),
        });
        if (LoopCut && LoopRepeated(pcs, cs)) DecisionRules.CutToEndTurn(d);
        return d;
    }

    static Decision EventDecision(EventModel ev)
    {
        if (EventOptionTracker.Pending is { IsFaulted: true } f)
            return new Decision(DecisionKind.Stuck) { Context = $"事件 {ev.Id.Entry} 的选项执行出错：{f.Exception!.GetBaseException().Message}" };
        if (EventOptionTracker.Pending is { IsCompleted: false })
            return new Decision(DecisionKind.Stuck) { Context = $"事件 {ev.Id.Entry} 的选项仍在执行，却没有可做的决策" };
        var d = DecisionRules.Event(ev, Me);
        if (d.Kind != DecisionKind.Event) return d;
        return DecisionRules.Bind(d, ch =>
        {
            if (PotionRun(ch) is { } run) return run;
            if (ch.Kind != ActionKind.EventOption) throw Unbound(ch);
            var opt = (MegaCrit.Sts2.Core.Events.EventOption)ch.A!;
            int k = ch.Slot;
            // NEventRoom.OptionButtonClicked：“继续”类选项直接调用 Chosen，不经过同步器
            return opt.IsProceed ? () => opt.Chosen() : DecisionRules.Act(() => RunManager.Instance.EventSynchronizer.ChooseLocalOption(k));
        });
    }

    /// <summary>
    /// 确定化（搜索用，2026-10-27 起）：把战斗里以后要用到的随机数换成由 seed 派生的新随机数，并重新打乱抽牌堆。
    /// 眼前的局面（手牌、弃牌堆、敌人这一回合已定的意图等玩家看得到的东西）不变，只换玩家看不到的未来。
    /// 不换的：地图、宝箱、开局等与本场战斗无关的随机数，以及个别卡牌、怪物自带的随机数（为数很少）。
    /// 已知的局限：被效果明确放到牌堆顶的牌，玩家其实知道位置，这里也一并打乱了。
    /// </summary>
    /// <param name="keepTop">
    /// 保留已知的抽牌堆顶（2026-11-16，局面复制方案 E1，reseed 请求带 "keep_top":true 时）：被效果明确放到牌堆顶、玩家知道位置的那一段
    /// （Observation.DrawTop.Known，观测格式 20 起编进帧里的同一份）原地不动，只洗下面的部分。不带时与原来完全相同。
    /// </param>
    /// <summary>
    /// 战斗后的奖励也确定化（2026-11-17，直播树搜索不让推演看到真实的战后奖励）：玩家的随机数流（奖励、商店、变牌、局外生成）换成由 seed 派生的新随机数，
    /// 卡牌稀有度与药水掉落的几率对象改用新的奖励随机数，遗物袋各稀有度的顺序重新打乱。reseed 请求带 "rewards":true 时在 Reseed 之后调用；不带时不变。
    /// 原因：Reseed 只换整局随机数流，战斗打完时生成的金币、药水、精英遗物用的是玩家随机数与遗物袋，推演走到奖励帧时看到的是真实的那一份。
    /// </summary>
    internal static void ReseedRewards(uint seed)
    {
        const System.Reflection.BindingFlags F = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
        var prs = Me.PlayerRng;
        var dict = (System.Collections.Generic.Dictionary<MegaCrit.Sts2.Core.Entities.Rngs.PlayerRngType, MegaCrit.Sts2.Core.Random.Rng>)
            typeof(MegaCrit.Sts2.Core.Random.PlayerRngSet).GetField("_rngs", F)!.GetValue(prs)!;
        foreach (var k in dict.Keys.ToList())
            dict[k] = new MegaCrit.Sts2.Core.Random.Rng(unchecked((ulong)seed * 0x9E3779B97F4A7C15UL + (ulong)(int)k * 0x632BE59BD9B4E019UL + 0x5EEDUL));
        var rewards = dict[MegaCrit.Sts2.Core.Entities.Rngs.PlayerRngType.Rewards];
        var rngField = typeof(MegaCrit.Sts2.Core.Odds.AbstractOdds).GetField("_rng", F)!;
        rngField.SetValue(Me.PlayerOdds.CardRarity, rewards);
        rngField.SetValue(Me.PlayerOdds.PotionReward, rewards);
        var deques = (System.Collections.Generic.Dictionary<MegaCrit.Sts2.Core.Entities.Relics.RelicRarity, System.Collections.Generic.List<MegaCrit.Sts2.Core.Models.RelicModel>>)
            typeof(MegaCrit.Sts2.Core.Runs.RelicGrabBag).GetField("_deques", F)!.GetValue(Me.RelicGrabBag)!;
        uint i = 0;
        foreach (var kv in deques.OrderBy(kv => (int)kv.Key))
            new MegaCrit.Sts2.Core.Random.Rng(unchecked((ulong)seed ^ (0xA5A5A5A5UL + 7919UL * ++i))).Shuffle(kv.Value);
    }

    internal static void Reseed(uint seed, bool keepTop = false)
    {
        var rs = State.Rng;
        foreach (var t in Enum.GetValues<MegaCrit.Sts2.Core.Entities.Rngs.RunRngType>())
        {
            if (t is MegaCrit.Sts2.Core.Entities.Rngs.RunRngType.UpFront or MegaCrit.Sts2.Core.Entities.Rngs.RunRngType.UnknownMapPoint
                or MegaCrit.Sts2.Core.Entities.Rngs.RunRngType.TreasureRoomRelics) continue;
            rs.MockRng(t, unchecked(seed * 2654435761u + (uint)t * 40503u + 1u));
        }
        var pile = Me.PlayerCombatState?.DrawPile;
        if (pile == null || pile.Cards.Count < 2) return;
        var cards = pile.Cards.ToList();
        if (keepTop)
        {
            int known = Observation.DrawTop.Known(pile);
            cards = cards.Skip(known).ToList();
            if (cards.Count < 2) return;
        }
        new MegaCrit.Sts2.Core.Random.Rng(unchecked(seed ^ 0x9E3779B9u)).Shuffle(cards);
        foreach (var c in cards) pile.RemoveInternal(c, silent: true);
        foreach (var c in cards) pile.AddInternal(c, -1, silent: true);
    }

    /// <summary>
    /// 休息处：必须先成功选一项才能离开；没有可用选项时直接可走（NRestSiteRoom 的继续按钮规则）。
    /// 满血屏蔽（2026-10-27 起）：休息一点血都回不了、也没有附带效果、又能升级时，不给“休息”候选（严格劣于升级）。
    /// </summary>
    Decision? RestDecision()
    {
        if (_roomLeft) return null;
        var sync = RunManager.Instance.RestSiteSynchronizer;
        var d = DecisionRules.Rest(sync.GetLocalOptions(), Me, _restChosen, _failed);
        if (d == null) return null;
        return DecisionRules.Bind(d, ch => PotionRun(ch) ?? ch.Kind switch
        {
            ActionKind.RestOption => RestRun(sync, ch.Slot),
            ActionKind.Leave => DecisionRules.Act(() => _roomLeft = true),   // 遗物允许多选时，选过一项后也可以直接走
            _ => throw Unbound(ch),
        });
    }

    static Func<Task> RestRun(MegaCrit.Sts2.Core.Multiplayer.Game.RestSiteSynchronizer sync, int k) => () => sync.ChooseLocalOption(k);

    Decision ShopDecision(MerchantRoom m)
    {
        var inv = RunManager.Instance.MerchantSynchronizer.GetLocalInventory();   // v0.113.0：货架从 MerchantRoom 挪到 MerchantSynchronizer（进店时 OnMerchantEntered 生成）
        // NMerchantCardRemoval：有遗物等禁止商店删牌时，进店即标记删牌已用
        if (!_shopInitialized)
        {
            _shopInitialized = true;
            if (inv.CardRemovalEntry is { } cre && !MegaCrit.Sts2.Core.Hooks.Hook.ShouldAllowMerchantCardRemoval(Me.RunState, Me)) cre.SetUsed();
        }
        return BindShop(DecisionRules.Shop(inv, Me, _failed), inv);
    }

    /// <summary>假商人（FakeMerchant 事件）：六个假遗物各 50 金币，扔 Foul Potion 开战。买卖照搬 NFakeMerchant 打开的商店界面，离开即走（HideScreen 打开地图）。</summary>
    Decision FakeMerchantDecision(FakeMerchant fm) => BindShop(DecisionRules.FakeMerchantShop(fm, Me, _failed), fm.Inventory);

    Decision BindShop(Decision d, MerchantInventory inv) => DecisionRules.Bind(d, ch => PotionRun(ch) ?? ch.Kind switch
    {
        // 删牌成功后游戏自己 SetUsed（v0.113.0 起）；取消删牌也算失败，本次进店不再提供
        ActionKind.Buy when ch.Ref is MerchantCardRemovalEntry removal =>
            async () => { if (await removal.OnTryPurchaseUnsynchronized(inv)) _failed.Clear(); else _failed.Add(removal); },
        // 购买会失败但不扣钱（如有禁用药水的遗物、牌加不进牌组）；买成功后局面变了，之前失败的可以再试
        ActionKind.Buy when ch.Ref is MerchantEntry e =>
            async () => { if (await e.OnTryPurchaseUnsynchronized(inv)) _failed.Clear(); else _failed.Add(e); },
        ActionKind.Leave => DecisionRules.Act(() => _roomLeft = true),
        _ => throw Unbound(ch),
    });

    /// <summary>宝箱：开箱（NTreasureRoom.OpenChest 中的逻辑部分）后选一个遗物或跳过。</summary>
    Decision? TreasureDecision(TreasureRoom room)
    {
        var sync = RunManager.Instance.TreasureRoomRelicSynchronizer;
        var relics = _chestOpened && !_relicDecided ? sync.CurrentRelics : null;
        var r = DecisionRules.Treasure(relics, Me, _chestOpened, _relicDecided, RewardsFlow.AutoRelics ? RewardsFlow.IsNoDownside : null);
        switch (r.Auto?.Kind)
        {
            case AutoKind.OpenChest:
            {
                _chestOpened = true;
                var t = Pump.Instance.Start(async () =>
                {
                    await room.DoNormalRewards();
                    await room.DoExtraRewardsIfNeeded();
                });
                if (t.IsFaulted) throw t.Exception!;
                return GetDecision();   // 开箱可能弹出额外奖励
            }
            case AutoKind.EmptyChest:
                // 空宝箱（如 SilverCrucible）：NTreasureRoomRelicCollection.AnimIn 中调用
                _relicDecided = true;
                if (relics != null) sync.CompleteWithNoRelics();
                return null;
            case AutoKind.TakeRelic:
            {
                // 宝箱里只有一件、且是无负面遗物：引擎直接拿（决策记录 162；多件可选时拿哪件仍是决策）
                _relicDecided = true;
                var pick = Pump.Instance.Start(async () => { sync.PickRelicLocally(0); await RunManager.Instance.ProceedFromTerminalRewardsScreenAsync(); });
                if (pick.IsFaulted) throw pick.Exception!;
                if (!pick.IsCompleted) _inflight.Add((pick, "自动拿宝箱遗物 " + relics![0].Id.Entry));
                return GetDecision();
            }
        }
        if (r.Decision is not { } d) return null;
        return DecisionRules.Bind(d, ch => PotionRun(ch) ?? ch.Kind switch
        {
            ActionKind.PickRelic => PickRelicRun(sync, ch.Slot),
            ActionKind.SkipRelic => async () => { _relicDecided = true; sync.SkipRelicLocally(); await RunManager.Instance.ProceedFromTerminalRewardsScreenAsync(); },
            _ => throw Unbound(ch),
        });
    }

    Func<Task> PickRelicRun(MegaCrit.Sts2.Core.Multiplayer.Game.TreasureRoomRelicSynchronizer sync, int k) =>
        async () => { _relicDecided = true; sync.PickRelicLocally(k); await RunManager.Instance.ProceedFromTerminalRewardsScreenAsync(); };

    Decision MapDecision()
    {
        var s = State;
        var d = DecisionRules.Map(s, Me);
        if (d.Kind != DecisionKind.Map) return d;
        return DecisionRules.Bind(d, ch => PotionRun(ch) ?? ch.Kind switch
        {
            ActionKind.MapMove => MapRun(s, (MapPoint)ch.A!),
            _ => throw Unbound(ch),
        });
    }

    static Func<Task> MapRun(RunState s, MapPoint dest) => DecisionRules.Act(() =>
    {
        var vote = new MapVote { coord = dest.coord, mapGenerationCount = RunManager.Instance.MapSelectionSynchronizer.MapGenerationCount };
        RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new VoteForMapCoordAction(Me, s.MapLocation, vote));
    });
}
