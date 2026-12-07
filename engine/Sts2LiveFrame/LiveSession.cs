// 실게임 호스트 어댑터 (설계서 4.2.3 "호스트 어댑터", 부록 B 진행 상태).
//
// 헤드리스 RunSession 이 Selector.Pending · FakeScreens · RewardsFlow 에서 입력을 얻어 DecisionRules 를 부르듯, LiveSession 은
// 모드의 LiveContext(없는 값은 게임 동기화기)에서 입력을 얻어 같은 DecisionRules 를 부른다. 실행 함수는 붙이지 않는다 — 후보마다
// 객체 참조 핸들을 만들고 실행은 모드가 한다(FrameKit.Capture).
//
// 인코더가 읽는 접합부(LiveSeams.cs 의 RunSession.Selecting / RewardsFlow.* / FakeScreens.CrystalSphere / AgentCardSelector.UsingPotion)는
// 포착 한 번 동안만 채우고 끝나면 비운다(ApplySeams / ClearSeams). 다음 포착이 이전 화면의 값을 읽는 일이 없게 한다.
//
// 진행 상태:
//   - 반복 국면 절단: LoopCutTracker(헤드리스와 같은 코드). "같은 결정 지점을 다시 포착"인지는 전투 기록 항목 수 + 포션 벨트로 가린다.
//   - 휴식 선택 완료·실패한 휴식 선택지: RestSiteSynchronizer.AfterPlayerOptionChosen 으로 방마다 추적(헤드리스 OnRestOptionChosen 과 같은 이벤트).
//   - 상점 구매 실패 목록, 방당 선택 취소 1회: 모드가 LiveContext 로 넘긴다(실행 결과를 아는 쪽이 모드다).
//   - 무진행 판정패(StallTurns): 실게임에 적용하지 않는다(설계서 4.2.3).

using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Sts2Headless;

namespace Sts2LiveFrame;

/// <summary>한 번의 판단 결과: 결정(후보 + 그 결정의 접합부 값), 자동 단계, 또는 결정 없음(사유).</summary>
internal sealed class LivePlan
{
    public LiveScreen Screen;
    public Decision? Decision;
    public AutoStep? Auto;
    public string? Why;
    // 인코더 접합부에 넣을 값
    public PendingCardChoice? Selecting;
    public IReadOnlyList<int> Selected = Array.Empty<int>();
    public PendingRewards? Pending;
    public RewardsSet? ActiveSet;
    public Reward? ActiveChoice;
    public IReadOnlySet<Reward>? ActiveAttempted;
    public MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame? Minigame;
    public PotionModel? UsingPotion;
    public bool UsingPotionOverride;
}

/// <summary>런 단위 키트 상태(헤드리스 RunSession 인스턴스에 해당). 런 상태 객체가 바뀌면 새로 만든다.</summary>
internal sealed class LiveSession
{
    static object? _state;
    static LiveSession _cur = new();

    internal readonly RunSession Run = new();
    readonly LoopCutTracker _loop = new();

    internal static LiveSession For(RunState state)
    {
        if (!ReferenceEquals(state, _state))
        {
            _state = state;
            _cur = new LiveSession();
            ClearSeams();
        }
        RestTracker.Attach();
        return _cur;
    }

    /// <summary>문맥에서 이번 결정을 판단한다(인코딩 전, 게임 상태를 바꾸지 않는다).</summary>
    internal LivePlan Decide(LiveContext ctx, RunState s, Player me, KitOptions opt)
    {
        var screen = ReferenceEquals(ctx, LiveContext.Combat) ? LiveScreen.Combat : ctx.Screen;
        var plan = new LivePlan { Screen = screen };
        // 보상 묶음 뷰(헤드리스 RewardsFlow.ActiveSet 등): 보상 화면에서 무언가를 받는 도중에 열린 화면이면 화면과 무관하게 채운다
        var attempted = new HashSet<Reward>(ctx.RewardAttempted ?? Enumerable.Empty<Reward>());
        if (ctx.RewardSet != null && ctx.ActiveReward != null && screen != LiveScreen.Rewards)
        {
            attempted.Add(ctx.ActiveReward);
            plan.ActiveSet = ctx.RewardSet; plan.ActiveChoice = ctx.ActiveReward; plan.ActiveAttempted = attempted;
        }
        if (ctx.UsingPotion != null) { plan.UsingPotion = ctx.UsingPotion; plan.UsingPotionOverride = true; }

        switch (screen)
        {
            case LiveScreen.Combat:
            {
                if (!CombatManager.Instance.IsInProgress) return Fail(plan, "combat: no combat in progress");
                var d = DecisionRules.Combat(me);
                if (d.Kind != DecisionKind.Combat) return Fail(plan, null);      // 출패 단계가 아님(정착 전): 조용히 null
                if (opt.LoopCut && me.PlayerCombatState is { } pcs && me.Creature.CombatState is { } cs && _loop.Repeated(me, pcs, cs, LoopStepKey(me)))
                    DecisionRules.CutToEndTurn(d);
                plan.Decision = d;
                return plan;
            }
            case LiveScreen.CardSelect:
            {
                if (ctx.SelectOptions is not { } options) return Fail(plan, "card_select: SelectOptions is required");
                var info = ctx.SelectMethod == null ? null
                    : new SelectInfo(ctx.SelectPromptTable, ctx.SelectPromptKey, ctx.SelectMethod, ctx.SelectEnchantment, ctx.SelectSource);
                var pc = new PendingCardChoice(options, ctx.SelectMin, ctx.SelectMax, ctx.SelectCancelable, info);
                var selected = ctx.SelectedIndices ?? Array.Empty<int>();
                var r = DecisionRules.CardSelect(pc, selected, ctx.SelectCancelUsed);
                plan.Decision = r.Decision; plan.Auto = r.Auto;
                plan.Selecting = pc; plan.Selected = selected;
                return plan;
            }
            case LiveScreen.CardReward:
            {
                if (ctx.RewardCards is not { } cards) return Fail(plan, "card_reward: RewardCards is required");
                plan.Decision = DecisionRules.CardReward(cards, ctx.RewardAlternatives ?? Array.Empty<MegaCrit.Sts2.Core.Entities.CardRewardAlternatives.CardRewardAlternative>(),
                    plan.ActiveSet, plan.ActiveAttempted, plan.ActiveChoice);
                return plan;
            }
            case LiveScreen.Bundle:
                if (ctx.Bundles is not { } bundles) return Fail(plan, "bundle: Bundles is required");
                plan.Decision = DecisionRules.Bundle(bundles);
                return plan;
            case LiveScreen.Rewards:
            {
                if (ctx.RewardSet is not { } set) return Fail(plan, "rewards: RewardSet is required");
                if (DecisionRules.AutoReward(set, attempted, opt.AutoGold, opt.AutoRelics ? KitData.IsNoDownside : null) is { } auto)
                {
                    plan.Auto = new AutoStep { Kind = AutoKind.TakeReward, Target = auto };
                    return plan;
                }
                var pr = new PendingRewards(set, attempted);
                plan.Pending = pr;
                plan.Decision = DecisionRules.Rewards(pr, me);
                return plan;
            }
            case LiveScreen.CrystalSphere:
                if (ctx.Minigame is not { } m) return Fail(plan, "crystal_sphere: Minigame is required");
                if (m.IsFinished) return Fail(plan, "crystal_sphere: minigame is finished");
                plan.Minigame = m;
                plan.Decision = DecisionRules.CrystalSphere(m);
                return plan;
            case LiveScreen.Event:
            {
                var ev = ctx.Event ?? RunManager.Instance.EventSynchronizer.GetLocalEvent();
                if (ev == null) return Fail(plan, "event: no local event");
                if (ev.IsFinished) return Fail(plan, $"event: {ev.Id.Entry} is finished");
                return Take(plan, DecisionRules.Event(ev, me));
            }
            case LiveScreen.Rest:
            {
                var opts = ctx.RestOptions ?? RunManager.Instance.RestSiteSynchronizer.GetLocalOptions();
                var (trackedChosen, trackedFailed) = RestTracker.For(s.CurrentRoom);
                var failed = new HashSet<object>(trackedFailed, ReferenceEqualityComparer.Instance);
                foreach (var f in ctx.RestFailed ?? Enumerable.Empty<object>()) failed.Add(f);
                var d = DecisionRules.Rest(opts, me, ctx.RestChosen ?? trackedChosen, failed);
                return d == null ? Fail(plan, "rest: no rest decision (nothing enabled, or only leaving is left)") : Take(plan, d);
            }
            case LiveScreen.Shop:
            {
                var failed = new HashSet<object>(ctx.ShopFailed ?? Enumerable.Empty<object>(), ReferenceEqualityComparer.Instance);
                // 가짜 상인(FakeMerchant 이벤트): 헤드리스와 같은 판별(아직 싸움을 시작하지 않은 가짜 상인)
                if (ctx.Inventory == null && s.CurrentRoom is EventRoom { CanonicalEvent: FakeMerchant }
                    && RunManager.Instance.EventSynchronizer.GetLocalEvent() is FakeMerchant { StartedFight: false } fm)
                    return Take(plan, DecisionRules.FakeMerchantShop(fm, me, failed));
                var inv = ctx.Inventory ?? RunManager.Instance.MerchantSynchronizer.GetLocalInventory();
                if (inv == null) return Fail(plan, "shop: no merchant inventory");
                return Take(plan, DecisionRules.Shop(inv, me, failed));
            }
            case LiveScreen.Treasure:
            {
                var relics = ctx.Relics ?? (IReadOnlyList<RelicModel>?)RunManager.Instance.TreasureRoomRelicSynchronizer.CurrentRelics;
                var r = DecisionRules.Treasure(relics, me, ctx.ChestOpened, relicDecided: false, opt.AutoRelics ? KitData.IsNoDownside : null);
                plan.Decision = r.Decision; plan.Auto = r.Auto;
                return plan;
            }
            case LiveScreen.Map:
                return Take(plan, DecisionRules.Map(s, me));
            default:
                return Fail(plan, $"unknown screen {(int)screen}");
        }
    }

    static LivePlan Take(LivePlan plan, Decision d)
    {
        if (d.Kind == DecisionKind.Stuck) return Fail(plan, "no candidates: " + d.Context);
        plan.Decision = d;
        return plan;
    }

    static LivePlan Fail(LivePlan plan, string? why)
    {
        plan.Decision = null; plan.Auto = null; plan.Why = why;
        return plan;
    }

    /// <summary>
    /// 반복 국면 절단의 "걸음 수" 키. 헤드리스는 실행한 결정 수를 쓰지만, 키트는 같은 결정 지점을 여러 번 포착할 수 있다(재요청 등).
    /// 카드 사용·포션 사용은 전투 기록 항목을 늘리거나 포션 벨트를 바꾸므로, 둘 다 그대로면 같은 지점의 재포착으로 보고 다시 세지 않는다.
    /// </summary>
    static string LoopStepKey(Player me) =>
        CombatManager.Instance.History.Entries.Count() + "|" + string.Join(",", me.PotionSlots.Select(p => p?.Id.Entry ?? "-"))
        + "|" + (me.PlayerCombatState?.Hand.Cards.Count ?? -1) + "|" + (me.PlayerCombatState?.Energy ?? -1);

    /// <summary>인코더 접합부에 이번 결정의 값을 넣는다.</summary>
    internal void ApplySeams(LivePlan plan)
    {
        Run.Selecting = plan.Selecting;
        Run.SelectedIndices = plan.Selected;
        RewardsFlow.Set(plan.Pending, plan.ActiveSet, plan.ActiveChoice, plan.ActiveAttempted);
        FakeScreens.CrystalSphere = plan.Minigame;
        if (plan.UsingPotionOverride) AgentCardSelector.Override(plan.UsingPotion);
    }

    /// <summary>접합부를 비운다(포착이 끝날 때마다).</summary>
    internal static void ClearSeams()
    {
        _cur.Run.Selecting = null;
        _cur.Run.SelectedIndices = Array.Empty<int>();
        RewardsFlow.Reset();
        FakeScreens.CrystalSphere = null;
        AgentCardSelector.Override(null, clear: true);
    }
}

/// <summary>휴식 방의 진행 상태(헤드리스 RunSession.OnRestOptionChosen 과 같은 이벤트). 방이 바뀌면 비운다.</summary>
internal static class RestTracker
{
    static MegaCrit.Sts2.Core.Multiplayer.Game.RestSiteSynchronizer? _sync;
    static object? _room;
    static bool _chosen;
    static readonly HashSet<object> _failed = new(ReferenceEqualityComparer.Instance);

    /// <summary>현재 RunManager 의 휴식 동기화기에 구독한다(런마다 새 동기화기면 옮겨 간다).</summary>
    internal static void Attach()
    {
        var sync = RunManager.Instance.RestSiteSynchronizer;
        if (ReferenceEquals(sync, _sync)) return;
        Detach();
        if (sync == null) return;
        sync.AfterPlayerOptionChosen += OnChosen;
        _sync = sync;
    }

    internal static void Detach()
    {
        if (_sync != null) { try { _sync.AfterPlayerOptionChosen -= OnChosen; } catch { } }
        _sync = null;
    }

    static void OnChosen(RestSiteOption option, bool success, ulong _)
    {
        Sync(RunManager.Instance.DebugOnlyGetState()?.CurrentRoom);
        if (success) _chosen = true;
        else _failed.Add(option);
    }

    static void Sync(object? room)
    {
        if (ReferenceEquals(room, _room)) return;
        _room = room; _chosen = false; _failed.Clear();
    }

    internal static (bool chosen, IReadOnlySet<object> failed) For(object? room)
    {
        Sync(room);
        return (_chosen, _failed);
    }
}

/// <summary>키트 데이터 폴더의 보조 목록(부작용 없는 유물 — 헤드리스 engine/catalog/no_downside_relics.txt 와 같은 파일).</summary>
internal static class KitData
{
    static HashSet<string> _noDownside = new();

    internal static int NoDownsideCount => _noDownside.Count;

    /// <summary>없으면 빈 목록(= 자동 수령 안 함)으로 두고 false.</summary>
    internal static bool LoadNoDownside(string path)
    {
        if (!File.Exists(path)) { _noDownside = new(); return false; }
        _noDownside = File.ReadAllLines(path).Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith('#')).ToHashSet();
        return true;
    }

    internal static bool IsNoDownside(RelicModel? r) => r != null && _noDownside.Contains(r.Id.Entry);
}
