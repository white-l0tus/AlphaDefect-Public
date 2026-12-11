using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

// 후보 열거 규칙 (SimAdvisor Direct Frame Bridge 설계서 4.2.3, Wave 2 W2-1).
//
// 헤드리스 RunSession 의 결정 메서드에서 "어떤 후보를 어떤 순서로 내는가"만 떼어 낸 정적 순수 함수들이다. 입력은 게임 모델 객체와
// 작은 진행 상태(이미 고른 카드, 실패한 선택지, 방당 취소 사용 여부 ...)이고, 출력은 실행 함수가 비어 있는(NoRun) Decision 이다.
// 이 파일은 학습·평가 엔진(Sts2Headless)과 실게임 키트(Sts2LiveFrame)가 소스 링크로 함께 컴파일한다:
//   - 헤드리스 RunSession 은 입력을 Selector.Pending · FakeScreens · RewardsFlow 에서 얻고, Bind 로 실행 함수를 붙인다.
//   - 키트 LiveSession 은 입력을 모드의 LiveContext 에서 얻고, 실행 대신 후보마다 객체 참조 핸들을 만든다.
// 후보 집합·순서·A/B/Key/F0–F2·Shown·Locked·Context·Selected 는 추출 전 RunSession 과 비트 단위로 같아야 한다(골든 cs_hash 게이트).
//
// 결정 없이 호스트가 자동으로 넘기는 단계(고를 것 없는 선택, 상자 열기, 빈 상자, 부작용 없는 유물·금화 자동 수령)는
// Decision 대신 AutoStep 으로 돌려준다. 헤드리스는 그 조작을 바로 실행하고, 실게임 모드는 모델에 묻지 않고 로컬로 수행한다.
// 이 단계들은 프레임도 후보도 만들지 않는다.
//
// 상태가 있는 호스트 규칙 중 반복 국면 절단(LoopCutTracker)은 여기 두어 두 호스트가 같은 코드를 쓰고,
// 무진행 판정패(RunSession.StallTurns)는 실게임에 적용하지 않으므로 RunSession 에 남긴다.

/// <summary>호스트가 결정 없이 수행하는 단계의 종류.</summary>
public enum AutoKind
{
    /// <summary>선택 화면에서 고를 것이 없다(상한 0, 또는 전부 골라야 하고 취소 불가): 앞에서부터 Count 장을 골라 바로 제출한다.</summary>
    SubmitSelection = 1,
    /// <summary>보물 방: 상자를 연다(NTreasureRoom.OpenChest 의 로직 부분).</summary>
    OpenChest = 2,
    /// <summary>보물 방: 빈 상자(유물 0개). 헤드리스는 TreasureRoomRelicSynchronizer.CompleteWithNoRelics 를 부른다.</summary>
    EmptyChest = 3,
    /// <summary>보물 방: 유물이 하나뿐이고 부작용 없는 유물이다. Slot 0 의 유물(Target)을 집고 진행한다.</summary>
    TakeRelic = 4,
    /// <summary>보상 화면: 금화 또는 부작용 없는 유물 보상(Target)을 바로 받는다(RewardsFlow.AutoGold / AutoRelics).</summary>
    TakeReward = 5,
}

/// <summary>결정 없이 호스트가 수행하는 한 단계.</summary>
public sealed class AutoStep
{
    public AutoKind Kind { get; init; }
    /// <summary>SubmitSelection: 제출할 장 수(선택지 0..Count-1).</summary>
    public int Count { get; init; }
    /// <summary>TakeRelic: 보물 유물 인덱스.</summary>
    public int Slot { get; init; } = -1;
    /// <summary>TakeRelic: 유물(RelicModel). TakeReward: 보상(Reward).</summary>
    public object? Target { get; init; }
    public override string ToString() => $"{Kind}{(Count > 0 ? $" x{Count}" : "")}{(Slot >= 0 ? $" #{Slot}" : "")}";
}

/// <summary>규칙 하나의 결과: 결정, 자동 단계, 또는 둘 다 없음(이 화면에서 할 결정이 없다 — 헤드리스는 다음 판단으로 넘어간다).</summary>
public readonly record struct RuleResult(Decision? Decision, AutoStep? Auto)
{
    public static RuleResult None => default;
    public static implicit operator RuleResult(Decision? d) => new(d, null);
    public static implicit operator RuleResult(AutoStep a) => new(null, a);
}

public static class DecisionRules
{
    /// <summary>규칙이 만든 후보의 실행 함수 자리. 헤드리스는 <see cref="Bind"/> 로 바꾸고, 키트는 실행하지 않는다(모드가 핸들로 실행).</summary>
    public static readonly Func<Task> NoRun = static () => throw new InvalidOperationException("DecisionRules: 실행 함수가 붙지 않은 후보(호스트가 Bind 해야 한다)");

    /// <summary>후보마다 실행 함수를 붙인다(후보 순서·내용은 그대로).</summary>
    public static Decision Bind(Decision d, Func<Choice, Func<Task>> exec)
    {
        for (int i = 0; i < d.Choices.Count; i++) d.Choices[i] = d.Choices[i] with { Run = exec(d.Choices[i]) };
        return d;
    }

    /// <summary>동기 실행 함수(Decision.Add 의 Action 판과 같은 포장).</summary>
    public static Func<Task> Act(Action run) => () => { run(); return Task.CompletedTask; };

    // ---------------------------------------------------------------- 전투

    /// <summary>
    /// 전투 턴(출패 단계). 출패 단계가 아니면 Stuck(헤드리스는 이때 기다린다. 실게임에서는 모드의 정착 장벽이 그 역할이다).
    /// 반복 국면 절단은 호스트가 <see cref="LoopCutTracker"/> 로 판단해 <see cref="CutToEndTurn"/> 을 적용한다.
    /// </summary>
    public static Decision Combat(Player me)
    {
        var pcs = me.PlayerCombatState;
        if (pcs == null || pcs.Phase != PlayerTurnPhase.Play) return new Decision(DecisionKind.Stuck) { Context = $"战斗中但不在出牌阶段（{pcs?.Phase}）" };
        var cs = me.Creature.CombatState!;
        var d = new Decision(DecisionKind.Combat) { Context = $"第 {pcs.TurnNumber} 回合" };
        var targets = new List<Creature?> { null };
        targets.AddRange(cs.Creatures.Where(c => c.IsAlive));
        foreach (CardModel c in PileType.Hand.GetPile(me).Cards)
        {
            if (!c.CanPlay(out _, out _)) continue;
            foreach (var t in targets)
                if (c.CanPlayTargeting(t))
                    d.Add(ActionKind.PlayCard, $"出 {c.Id.Entry}{TargetLabel(t)}", NoRun, a: c, b: t);
        }
        foreach (var p in UsablePotions(me, inCombat: true))
            foreach (var t in targets)
                if (p.IsValidTarget(t))
                    d.Add(ActionKind.UsePotion, $"用 {p.Id.Entry}{TargetLabel(t)}", NoRun, a: p, b: t);
        d.Add(ActionKind.EndTurn, "结束回合", NoRun);
        return d;
    }

    /// <summary>반복 국면 절단: 후보를 마지막 "턴 종료" 하나로 줄인다.</summary>
    public static void CutToEndTurn(Decision d)
    {
        var end = d.Choices[^1];
        d.Choices.Clear(); d.Choices.Add(end);
    }

    static string TargetLabel(Creature? t) => t == null ? "" : t.IsPlayer ? " → 自己" : $" → {t.Monster?.Id.Entry}";

    /// <summary>与 NPotionPopup 的可用条件一致。</summary>
    public static IEnumerable<PotionModel> UsablePotions(Player me, bool inCombat) =>
        me.CanUseOrRemovePotions && !me.Creature.IsDead
            ? me.Potions.Where(p => !p.IsQueued && p.PassesCustomUsabilityCheck &&
                                   (p.Usage == PotionUsage.AnyTime || (inCombat && p.Usage == PotionUsage.CombatOnly)))
            : Enumerable.Empty<PotionModel>();

    /// <summary>丢药水候选（Slot = 药水栏下标）。</summary>
    static void AddPotionDiscards(Decision d, Player me)
    {
        if (!me.CanUseOrRemovePotions) return;
        var slots = me.PotionSlots;
        for (int i = 0; i < slots.Count; i++)
            if (slots[i] is { IsQueued: false } p)
                d.Add(ActionKind.DiscardPotion, "丢弃 " + p.Id.Entry, NoRun, a: p, slot: i);
    }

    /// <summary>
    /// 战斗外使用“随时可用”的药水（NPotionPopup：顶栏药水随时可点；含在商店、假商人处扔 Foul Potion）。
    /// 加在奖励、事件、休息处、商店、宝箱、地图决策上；选牌、卡牌奖励等全屏选择界面上不加。
    /// 丢弃药水不随这里提供（2026-10-25 起，用户决定）：原版随时可丢，但模型几乎把领到的药水都在下一个地图决策丢掉，
    /// 现在只在需要腾位置领新药水时提供——奖励界面上有没领的药水（Rewards）、商店里有买得起的药水（Shop），且药水栏已满。
    /// </summary>
    static void AddPotionActions(Decision d, Player me)
    {
        foreach (var p in UsablePotions(me, inCombat: false))
            if (p.IsValidTarget(me.Creature) || p.IsValidTarget(null))
                d.Add(ActionKind.UsePotion, "用 " + p.Id.Entry, NoRun, a: p);
    }

    // ---------------------------------------------------------------- 지도

    /// <summary>지도: 갈 수 있는 노드(열 순서) + 전투 밖 포션 사용(use_potion_ooc). 갈 곳이 없으면 Stuck.</summary>
    public static Decision Map(RunState s, Player me)
    {
        var cur = s.CurrentMapPoint;
        var d = new Decision(DecisionKind.Map) { Context = $"第 {s.CurrentActIndex + 1} 幕 {(cur == null ? "起点" : $"({cur.coord.col},{cur.coord.row})")}" };
        foreach (var p in RunSessionMap.Travelable(s).OrderBy(p => p.coord.col))
            d.Add(ActionKind.MapMove, $"→ ({p.coord.col},{p.coord.row}) {p.PointType}", NoRun, a: p);
        if (d.Choices.Count == 0) return new Decision(DecisionKind.Stuck) { Context = $"地图上没有可去的节点（房间 {s.CurrentRoom?.GetType().Name}）" };
        AddPotionActions(d, me);
        return d;
    }

    // ---------------------------------------------------------------- 이벤트

    /// <summary>
    /// 不提供的事件选项（键为 TextKey），每一项写明原因。
    /// TRIAL 的 DOUBLE_DOWN：只弹出“放弃本局”确认框（NAbandonRunConfirmPopup），等于认输。
    /// </summary>
    static readonly HashSet<string> ExcludedEventOptions = new() { "TRIAL.pages.REJECT.options.DOUBLE_DOWN" };

    /// <summary>이벤트 선택지(Slot = CurrentOptions 의 인덱스, B = 마우스를 올리면 보이는 카드·유물·포션). 고를 것이 없으면 Stuck.</summary>
    public static Decision Event(EventModel ev, Player me)
    {
        var d = new Decision(DecisionKind.Event) { Context = ev.Id.Entry };
        var opts = ev.CurrentOptions;
        for (int i = 0; i < opts.Count; i++)
        {
            if (opts[i].IsLocked || ExcludedEventOptions.Contains(opts[i].TextKey)) continue;
            var opt = opts[i];
            d.Add(ActionKind.EventOption, opt.TextKey, NoRun, a: opt, b: HoverObject(opt), slot: i);
        }
        if (d.Choices.Count == 0) return new Decision(DecisionKind.Stuck) { Context = $"事件 {ev.Id.Entry} 没有可选项" };
        AddPotionActions(d, me);
        return d;
    }

    /// <summary>选项悬浮提示里的第一张卡牌、第一件遗物或药水（选项本身附带的遗物除外）：界面上鼠标移到选项上就看得到，比如要失去的那张牌、换来的遗物。</summary>
    static object? HoverObject(MegaCrit.Sts2.Core.Events.EventOption opt)
    {
        if (opt.HoverTips == null) return null;
        foreach (var t in opt.HoverTips)
        {
            object? m = t is MegaCrit.Sts2.Core.HoverTips.CardHoverTip ct ? ct.Card
                : t is MegaCrit.Sts2.Core.HoverTips.HoverTip ht ? ht.CanonicalModel : null;
            if (m is CardModel or PotionModel || (m is RelicModel r && r.Id != opt.Relic?.Id)) return m;
        }
        return null;
    }

    // ---------------------------------------------------------------- 휴식

    /// <summary>
    /// 休息回血的预计（观测格式版本 8 起进休息选项的记录，也用于满血屏蔽）：实际能回的血（名义回血量与缺的血取小）、
    /// 名义回血量（HealRestSiteOption.GetHealAmount，含皇家枕头等加成）、休息附带的其他效果条数——给休息加了说明文字
    /// 又不改回血量的钩子（捕梦网、小邮箱、石头加湿器等），只改回血量的（皇家枕头）不算。
    /// </summary>
    public static (int actual, int nominal, int extra) RestHealInfo(Player p)
    {
        var cr = p.Creature;
        int nominal = (int)HealRestSiteOption.GetHealAmount(p);
        int actual = Math.Clamp(nominal, 0, Math.Max(0, cr.MaxHp - cr.CurrentHp));
        int extra = 0;
        foreach (var m in p.RunState.IterateHookListeners(null))
        {
            int n = m.ModifyExtraRestSiteHealText(p, Array.Empty<MegaCrit.Sts2.Core.Localization.LocString>()).Count;
            if (n > 0 && m.ModifyRestSiteHealAmount(cr, 100m) == 100m) extra += n;
        }
        return (actual, nominal, extra);
    }

    /// <summary>
    /// 休息处：必须先成功选一项才能离开；没有可用选项时直接可走（NRestSiteRoom 的继续按钮规则）。
    /// 满血屏蔽（2026-10-27 起）：休息一点血都回不了、也没有附带效果、又能升级时，不给“休息”候选（严格劣于升级）。
    /// restChosen：这个房间里已成功选过一项；failed：这个房间里执行失败过的选项（失败不改变局面，不再提供）。
    /// 没有决策时（没有可用选项）返回 null。Slot = GetLocalOptions 的下标。
    /// </summary>
    public static Decision? Rest(IReadOnlyList<RestSiteOption> opts, Player me, bool restChosen, IReadOnlySet<object>? failed)
    {
        var d = new Decision(DecisionKind.RestSite);
        bool canSmith = opts.Any(o => o is SmithRestSiteOption && o.IsEnabled && !Failed(failed, o));
        for (int i = 0; i < opts.Count; i++)
        {
            if (!opts[i].IsEnabled || Failed(failed, opts[i])) continue;
            if (opts[i] is HealRestSiteOption && canSmith && RestHealInfo(me) is { actual: 0, extra: 0 }) continue;
            d.Add(ActionKind.RestOption, opts[i].OptionId, NoRun, a: opts[i], slot: i);
        }
        if (d.Choices.Count == 0) return null;
        if (restChosen) d.Add(ActionKind.Leave, "离开", NoRun);   // 遗物允许多选时，选过一项后也可以直接走
        if (restChosen && d.Choices.Count == 1) return null;
        AddPotionActions(d, me);
        return d;
    }

    static bool Failed(IReadOnlySet<object>? failed, object o) => failed != null && failed.Contains(o);

    // ---------------------------------------------------------------- 상점

    /// <summary>
    /// 商店（进店处理——禁止删牌时标记删牌已用——是宿主的事，实机由游戏界面自己做）。failed：本次进店购买失败过的条目（含取消的删牌）。
    /// Buy 候选：A = 条目里的卡牌、遗物、药水（删牌为条目本身），Ref = 条目（MerchantEntry），F0 = 价格。
    /// </summary>
    public static Decision Shop(MerchantInventory inv, Player me, IReadOnlySet<object>? failed)
    {
        var d = new Decision(DecisionKind.Shop) { Context = $"金币 {me.Gold}" };
        AddShopEntries(d, inv, me, failed);
        d.Add(ActionKind.Leave, "离开", NoRun);
        AddPotionActions(d, me);   // 含 Foul Potion 扔向商人（+100 金币）
        // 药水栏满、店里有买得起的药水时，可以先丢一瓶腾位置再买
        if (!me.HasOpenPotionSlots && inv.AllEntries.Any(e => e is MerchantPotionEntry && e.IsStocked && e.EnoughGold && !Failed(failed, e)))
            AddPotionDiscards(d, me);
        // 栏满时药水不能买、不是候选，但货架上照样摆着、标着价
        if (!me.HasOpenPotionSlots)
            foreach (var e in inv.AllEntries) if (e is MerchantPotionEntry { Model: { } p } && e.IsStocked) d.Shown.Add((p, Zone.Offer, e.Cost));
        return d;
    }

    /// <summary>假商人（FakeMerchant 事件）：六个假遗物各 50 金币，扔 Foul Potion 开战。买卖照搬 NFakeMerchant 打开的商店界面，离开即走（HideScreen 打开地图）。</summary>
    public static Decision FakeMerchantShop(FakeMerchant fm, Player me, IReadOnlySet<object>? failed)
    {
        var d = new Decision(DecisionKind.Shop) { Context = $"假商人 金币 {me.Gold}" };
        AddShopEntries(d, fm.Inventory, me, failed);
        d.Add(ActionKind.Leave, "离开", NoRun);
        AddPotionActions(d, me);
        return d;
    }

    static void AddShopEntries(Decision d, MerchantInventory inv, Player me, IReadOnlySet<object>? failed)
    {
        foreach (MerchantEntry e in inv.AllEntries)
        {
            // 版本 19（决策记录 227）：买不起的商品不是候选，但记进观测（货架上看得到、标着价）
            if (e.IsStocked && !e.EnoughGold && !Failed(failed, e) && e is not MerchantCardRemovalEntry { Used: true }) d.Locked.Add((EntryObject(e), e.Cost));
            if (!e.IsStocked || !e.EnoughGold || Failed(failed, e)) continue;
            if (e is MerchantPotionEntry && !me.HasOpenPotionSlots) continue;
            if (e is MerchantCardRemovalEntry removal)
            {
                // 删牌成功后游戏自己 SetUsed（v0.113.0 起；之前由 HeadlessFixes 补）；取消删牌也算失败，本次进店不再提供
                if (removal.Used) continue;
                d.Add(ActionKind.Buy, $"买 删牌 ({e.Cost})", NoRun, a: removal, f0: e.Cost, @ref: removal);
                continue;
            }
            // 购买会失败但不扣钱（如有禁用药水的遗物、牌加不进牌组）；买成功后局面变了，之前失败的可以再试
            d.Add(ActionKind.Buy, $"买 {EntryLabel(e)} ({e.Cost})", NoRun, a: EntryObject(e), f0: e.Cost, @ref: e);
        }
    }

    /// <summary>商品对应的游戏对象：卡牌、遗物、药水本身，删牌为条目本身。</summary>
    public static object EntryObject(MerchantEntry e) => e switch
    {
        MerchantCardEntry c => c.CreationResult!.Card,
        MerchantRelicEntry { Model: { } r } => r,
        MerchantPotionEntry { Model: { } p } => p,
        _ => e,
    };

    static string EntryLabel(MerchantEntry e) => e switch
    {
        MerchantCardEntry c => c.CreationResult!.Card.Id.Entry,
        MerchantRelicEntry r => r.Model?.Id.Entry ?? "遗物",
        MerchantPotionEntry p => p.Model?.Id.Entry ?? "药水",
        MerchantCardRemovalEntry => "删牌",
        _ => e.GetType().Name,
    };

    // ---------------------------------------------------------------- 보물

    /// <summary>
    /// 宝箱：开箱（NTreasureRoom.OpenChest 中的逻辑部分）后选一个遗物或跳过。
    /// chestOpened = false → 自动“开箱”；relicDecided → 没有决策；空宝箱（如 SilverCrucible）→ 自动“空箱”；
    /// 宝箱里只有一件、且 autoTake 认为无负面 → 自动拿（决策记录 162；多件可选时拿哪件仍是决策）。PickRelic 的 Slot = 遗物下标。
    /// </summary>
    public static RuleResult Treasure(IReadOnlyList<RelicModel>? relics, Player me, bool chestOpened, bool relicDecided, Func<RelicModel?, bool>? autoTake)
    {
        if (!chestOpened) return new AutoStep { Kind = AutoKind.OpenChest };
        if (relicDecided) return RuleResult.None;
        if (relics == null || relics.Count == 0) return new AutoStep { Kind = AutoKind.EmptyChest };
        if (autoTake != null && relics.Count == 1 && autoTake(relics[0])) return new AutoStep { Kind = AutoKind.TakeRelic, Slot = 0, Target = relics[0] };
        var d = new Decision(DecisionKind.Treasure);
        for (int i = 0; i < relics.Count; i++)
            d.Add(ActionKind.PickRelic, "拿 " + relics[i].Id.Entry, NoRun, a: relics[i], slot: i);
        d.Add(ActionKind.SkipRelic, "跳过", NoRun);
        AddPotionActions(d, me);
        return d;
    }

    // ---------------------------------------------------------------- 카드 선택

    /// <summary>
    /// 选牌界面的有效张数：max = min(上限, 选项数)，min = min(下限, max)。
    /// 从牌组里选牌升级（休息处锻造、事件等，CardSelectCmd.FromDeckForUpgrade）：只要有能升级的牌，就不许取消、至少选一张
    /// （2026-10-26 用户决定。原版界面可以关掉选牌、回到休息处改选别的，回放里 11 次升级选牌有 4 次这样空走一趟）。
    /// </summary>
    public static (int min, int max, bool upgrade) SelectBounds(PendingCardChoice pc)
    {
        int max = Math.Min(pc.Max, pc.Options.Count);
        int min = Math.Min(pc.Min, max);
        bool upgrade = pc.Info?.Method == "FromDeckForUpgrade" && max > 0;
        if (upgrade) min = Math.Max(min, 1);
        return (min, max, upgrade);
    }

    /// <summary>
    /// 选牌界面拆成逐张选：selected 是已选的 Options 下标；cancelUsedHere：这个房间已经取消过一次选牌
    /// （每个房间只给一次取消，之后的选牌必须选完，防止“点开选项—取消—再点开”来回打转）。
    /// 没得选（上限为 0，或必须全选且不能取消）时自动提交，不占一个决策。SelectCard 的 Slot = Options 下标。
    /// </summary>
    public static RuleResult CardSelect(PendingCardChoice pc, IReadOnlyList<int> selected, bool cancelUsedHere)
    {
        var (min, max, upgrade) = SelectBounds(pc);
        bool cancel = pc.Cancelable && !upgrade && selected.Count == 0 && !cancelUsedHere;
        if (max == 0 || (min == max && max == pc.Options.Count && !cancel)) return new AutoStep { Kind = AutoKind.SubmitSelection, Count = max };
        var d = new Decision(DecisionKind.CardSelect) { Context = $"选 {min}..{max} 张，已选 {selected.Count}", Selected = selected.Count };
        // 升级类选牌（牌组里选牌升级、战斗中从手牌选牌升级等）：候选的对象 B 是这张牌升级后的样子（观测格式版本 9，同游戏界面的升级预览）
        bool upgradeAny = pc.Info?.Method is { } meth && meth.Contains("ForUpgrade");
        for (int i = 0; i < pc.Options.Count; i++)
        {
            if (selected.Contains(i)) continue;
            d.Add(ActionKind.SelectCard, "选 " + pc.Options[i].Id.Entry, NoRun, a: pc.Options[i], b: upgradeAny ? Observation.UpgradedCopy(pc.Options[i]) : null, slot: i);
        }
        if (selected.Count >= min) d.Add(ActionKind.ConfirmSelection, "确认", NoRun);
        // 关闭按钮（如锻造、删牌界面）：返回空集，调用方按“没选”处理
        if (cancel) d.Add(ActionKind.Leave, "取消", NoRun);
        return d;
    }

    // ---------------------------------------------------------------- 카드 보상 · 묶음 · 보상 화면 · 수정구

    /// <summary>卡牌奖励里的牌作为“看得到但不是候选”的记录（版本 18），区域为这个奖励所在的组。</summary>
    static void ShowRewardCards(Decision d, RewardsSet set, MegaCrit.Sts2.Core.Rewards.CardReward cr)
    {
        var z = Observation.RewardZone(set, cr);
        foreach (var c in cr.Cards) d.Shown.Add((c, z, 0));
    }

    /// <summary>这一组里还没领、也还能领的奖励（不含 except）：已领的、打开过又放弃的卡牌奖励不算。</summary>
    public static IEnumerable<Reward> Unclaimed(RewardsSet set, IReadOnlySet<Reward>? attempted, Reward? except) =>
        set.Rewards.Where(r => !r.SuccessfullySelected && r != except && (attempted == null || !attempted.Contains(r)));

    /// <summary>
    /// 卡牌奖励界面：选一张牌（Slot = 牌下标），或选一个替代项（跳过、重抽等，Slot = 牌数 + 替代项下标，Key = 替代项词表键）。
    /// activeSet / attempted / active：这次卡牌奖励来自奖励界面时的那一组奖励、已领或放弃过的、正在打开的这一个（不是来自奖励界面时为 null）。
    /// </summary>
    public static Decision CardReward(IReadOnlyList<CardModel> cards, IReadOnlyList<CardRewardAlternative> alternatives,
        RewardsSet? activeSet, IReadOnlySet<Reward>? attempted, Reward? active)
    {
        var d = new Decision(DecisionKind.CardReward);
        // 版本 18（决策记录 210）：同一组里其余没领的奖励照样在观测里：别的卡牌奖励（选项记录与它的牌，分组区域）、药水、遗物、金币
        if (activeSet is { } set)
            foreach (var r in Unclaimed(set, attempted, active))
            {
                d.Shown.Add((r, Zone.Offer, 0));
                if (r is MegaCrit.Sts2.Core.Rewards.CardReward other) ShowRewardCards(d, set, other);
            }
        for (int i = 0; i < cards.Count; i++) d.Add(ActionKind.PickCardReward, "拿 " + cards[i].Id.Entry, NoRun, a: cards[i], slot: i);
        for (int i = 0; i < alternatives.Count; i++)
            d.Add(ActionKind.CardRewardAlt, alternatives[i].OptionId, NoRun, key: Vocab.Alt(alternatives[i].OptionId), slot: cards.Count + i);
        return d;
    }

    /// <summary>三选一卡包：界面上两包的牌全部亮出（NChooseABundleSelectionScreen），按包分到区域“第 1 包”“第 2 包”。Slot = F0 = 卡包序号。</summary>
    public static Decision Bundle(IReadOnlyList<IReadOnlyList<CardModel>> bundles)
    {
        var d = new Decision(DecisionKind.Bundle);
        for (int i = 0; i < bundles.Count; i++)
        {
            foreach (var c in bundles[i]) d.Shown.Add((c, i == 0 ? Zone.Pack1 : Zone.Pack2, 0));
            d.Add(ActionKind.PickBundle, "卡包 " + string.Join("+", bundles[i].Select(c => c.Id.Entry)), NoRun, a: bundles[i].FirstOrDefault(), f0: i, slot: i);
        }
        return d;
    }

    /// <summary>
    /// 奖励界面：领一个奖励（A = 奖励）或离开。NeowsBones 等不许跳过（NRewardsScreen 禁用跳过按钮）：还有能领的就不能走。
    /// 自动领的金币、无负面遗物不在这里（见 <see cref="AutoReward"/>，宿主在挂起这个决策之前先领掉）。
    /// </summary>
    public static Decision Rewards(PendingRewards pr, Player me)
    {
        var d = new Decision(DecisionKind.Rewards) { Context = pr.IsTerminal ? "战斗奖励" : "额外奖励" };
        var available = pr.Available;
        foreach (var r in available) d.Add(ActionKind.TakeReward, "领 " + RewardLabel(r), NoRun, a: r);
        // 版本 18（决策记录 210）：每个没领的卡牌奖励的牌都亮出来，区域按它在这组奖励里的先后分到“第 1/2/3 组奖励”（同组的选项记录也在这个区域）
        foreach (var r in available) if (r is MegaCrit.Sts2.Core.Rewards.CardReward cr) ShowRewardCards(d, pr.Set, cr);
        if (!pr.Set.DisallowSkipping || available.Count == 0) d.Add(ActionKind.Leave, "离开", NoRun);
        AddPotionActions(d, me);
        // 药水栏满、界面上还有没领的药水时，可以先丢一瓶腾位置（战斗结束和事件给的药水都走这个界面）
        if (!me.HasOpenPotionSlots && pr.Set.Rewards.Any(r => r is PotionReward && !r.SuccessfullySelected))
        {
            AddPotionDiscards(d, me);
            // 栏满时这瓶药水领不了、不是候选，但界面上照样显示
            foreach (var r in pr.Set.Rewards) if (r is PotionReward { Potion: not null } p && !p.SuccessfullySelected) d.Shown.Add((p, Zone.Offer, 0));
        }
        return d;
    }

    /// <summary>
    /// 奖励界面上由宿主直接领、不作为决策的奖励（先金币后遗物）：
    /// 金币（autoGold，决策记录 68 起默认自动：领金币没有坏处，可策略几乎从不领）；
    /// 无负面遗物（autoRelic 判定，决策记录 162：拿了不会比不拿差；“多选一”联动组里的不算，拿哪件仍是决策）。
    /// attempted：这一组里已领或放弃过的奖励。
    /// </summary>
    public static Reward? AutoReward(RewardsSet set, IReadOnlySet<Reward> attempted, bool autoGold, Func<RelicModel?, bool>? autoRelic)
    {
        if (autoGold && set.Rewards.FirstOrDefault(r => r is GoldReward && !r.SuccessfullySelected && !attempted.Contains(r)) is { } gold) return gold;
        if (autoRelic != null && set.Rewards.FirstOrDefault(r => r is RelicReward rr && rr.ParentRewardSet == null && autoRelic(rr.Relic) && !r.SuccessfullySelected && !attempted.Contains(r)) is { } relic)
            return relic;
        return null;
    }

    static string RewardLabel(Reward r) => r switch
    {
        GoldReward => "金币",
        PotionReward p => "药水 " + p.Potion?.Id.Entry,
        RelicReward rr => "遗物 " + rr.Relic?.Id.Entry,
        MegaCrit.Sts2.Core.Rewards.CardReward => "卡牌奖励",
        _ => r.GetType().Name,
    };

    /// <summary>
    /// Crystal Sphere：每次占卜选工具和格子（NCrystalSphereScreen 的 SetTool + CellClicked）。小工具揭开一格，大工具揭开 3×3。
    /// MinigameCell：F0 = x，F1 = y，F2 = 工具（0 小 1 大），Ref = 格子。
    /// </summary>
    public static Decision CrystalSphere(MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame m)
    {
        var d = new Decision(DecisionKind.Minigame) { Context = $"Crystal Sphere 剩余 {m.DivinationCount} 次" };
        int w = m.GridSize.X, h = m.GridSize.Y;
        for (int x = 0; x < w; x++)
        for (int y = 0; y < h; y++)
        {
            var cell = m.cells[x, y];
            if (!cell.IsHidden) continue;   // NCrystalSphereCell：只有未揭开的格子能点，两种工具都一样
            d.Add(ActionKind.MinigameCell, $"小 ({x},{y})", NoRun, f0: x, f1: y, f2: 0, @ref: cell);
            d.Add(ActionKind.MinigameCell, $"大 ({x},{y})", NoRun, f0: x, f1: y, f2: 1, @ref: cell);
        }
        return d;
    }
}

/// <summary>
/// 局面重复截断（RunSession.LoopCut 的状态部分，两个宿主共用）。同一个玩家回合里，每次给出出牌决策时记下局面：
/// 手牌（卡牌 ID 与升级次数的多重集合）、玩家生命、活着的敌人数、药水栏；同一局面再次出现、活着的敌人生命加格挡的合计与上一次出现时相比
/// 变化不到 max(1, 1%)、能量与星、格挡也都没有比上一次少时，这个局面的连续次数加 1，否则从 1 重新数。连续 4 次以上时：
/// 这一串里格挡一直没涨的结束回合；涨过的，只在现在结束回合预计不掉血（Observation.EndTurnPreview 的 worstLoss）时才结束。
/// 详细的来由见 RunSession.LoopCut 的说明。
/// </summary>
public sealed class LoopCutTracker
{
    readonly Dictionary<string, (double foes, int energy, int stars, int block, int run, bool grew)> _seen = new();
    object? _combat;
    int _turn = -1;
    object? _step;
    bool _last;

    /// <summary>最近一次判定的局面（截断时宿主写日志用）。</summary>
    public string Sig { get; private set; } = "";
    public int Run { get; private set; }
    public double FoesTotal { get; private set; }
    public int Block { get; private set; }
    public bool Grew { get; private set; }
    /// <summary>最近一次调用是否重新判定了（false：同一步重复取决策，直接返回上次的结果）。</summary>
    public bool Fresh { get; private set; }

    /// <summary>
    /// 这一步是否截断。step：宿主的“走过的步数”键——同一个局面重复取决策（没走新的一步）时键不变，不重复计数。
    /// </summary>
    public bool Repeated(Player me, PlayerCombatState pcs, ICombatState cs, object step)
    {
        if (!ReferenceEquals(cs, _combat) || pcs.TurnNumber != _turn)
        {
            _seen.Clear(); _combat = cs; _turn = pcs.TurnNumber; _step = null;
        }
        Fresh = false;
        if (_step != null && _step.Equals(step)) return _last;       // 同一个局面重复取决策（没走新的一步）不重复计数
        _step = step;
        Fresh = true;
        var foes = cs.Creatures.Where(c => !c.IsPlayer && c.Side != me.Creature.Side && c.IsAlive).ToList();
        double total = foes.Sum(c => (double)c.CurrentHp + c.Block);
        string sig = string.Join(",", pcs.Hand.Cards.Select(c => $"{c.Id.Entry}+{c.CurrentUpgradeLevel}").OrderBy(x => x, StringComparer.Ordinal))
                     + $"|{me.Creature.CurrentHp}|{foes.Count}"
                     // 药水栏也算进局面：连用几瓶不加血不加格挡的药水时手牌、血量都没变，但药水用掉了，不是回到原状（第一次上线时误截断的多是这种）
                     + "|" + string.Join(",", me.PotionSlots.Select(x => x?.Id.Entry ?? "-"));
        // 能量比上一次同局面时少了不算重复：花能量的循环会自己停（被塞满黏液时连出黏液，敌人往手里补新的，手牌看着没变；第二版上线时误截断的就是这种）。
        // 能量不变或变多照算（猎人杀手那局是 0 费的闪耀打击）。星同理：粒子墙（0 能量、2 星、回到手里）在敏捷被压到很低、格挡加不上时会连出，
        // 但每次花 2 星、星用完就停（第三版上线后剩下的 3 次截断都是它）；猎人杀手那局每圈 +2 星，照算
        int run = 1, energy = pcs.Energy, stars = pcs.Stars, block = me.Creature.Block;
        bool grew = false;
        if (_seen.TryGetValue(sig, out var prev) && Math.Abs(total - prev.foes) < Math.Max(1.0, 0.01 * prev.foes) && energy >= prev.energy && stars >= prev.stars
            && block >= prev.block)
        {
            run = prev.run + 1;
            grew = prev.grew || block > prev.block;
        }
        _seen[sig] = (total, energy, stars, block, run, grew);
        _last = run >= 4 && (!grew || WorstLossIfEndTurn(cs, me) <= 0);
        Sig = sig; Run = run; FoesTotal = total; Block = block; Grew = grew;
        return _last;
    }

    /// <summary>现在结束回合预计最多掉多少血（回合结束预演的最坏情况：随机目标的伤害不算击杀）；算不出时按会掉血处理。</summary>
    static float WorstLossIfEndTurn(ICombatState cs, Player me)
    {
        try { Observation.EndTurnPreview(cs, me, out float worst, out _, out _, out _, out _); return worst; }
        catch { return float.MaxValue; }
    }
}

public static class RunSessionMap
{
    /// <summary>可前往的节点，规则照搬 NMapScreen.RecalculateTravelability。</summary>
    public static IEnumerable<MapPoint> Travelable(RunState s)
    {
        var map = s.Map;
        if (s.VisitedMapCoords.Count == 0) return new[] { map.StartingMapPoint };
        MapCoord last = s.VisitedMapCoords[^1];
        if (map.SecondBossMapPoint != null && last == map.BossMapPoint.coord) return new[] { map.SecondBossMapPoint };
        if (last.row == map.GetRowCount() - 1) return new[] { map.BossMapPoint };
        var point = map.GetPoint(last);
        return point == null ? new[] { map.StartingMapPoint } : MapTravel.GetTravelablePointsFrom(s, point);
    }
}
