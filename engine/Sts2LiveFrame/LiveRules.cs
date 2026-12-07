// 실게임 결정 열거 (Wave 0: 전투 턴만).
//
// 헤드리스 RunSession.CombatDecision 과 같은 후보 집합·같은 순서를 만든다. 실행 함수(Choice.Run)는 비워 둔다 —
// 키트는 열거·인코딩만 하고, 실행은 모드가 핸들의 객체 참조로 한다(설계서 4.2.2).
//
// Wave 2 에서 이 본문은 헤드리스와 공유하는 Engine/DecisionRules.cs 로 옮겨지고 이 파일은 사라진다(설계서 4.2.3, W2-1).
// 그 전까지 헤드리스와의 차이는 아래 두 가지뿐이며 모두 의도적이다:
//   - 반복 국면 절단(RunSession.LoopCut): 같은 회차 안 4회 이상 반복 국면에서 후보를 "턴 종료" 하나로 줄이는 평가 호스트 규칙.
//     이력(이전 결정들)이 필요해 무상태 W0 키트에는 없다. 후보 수가 다르게 나오는 경우는 무한 루프 국면뿐이다.
//   - 무진행 판정패(RunSession.StallTurns): 실게임에서는 적용하지 않는다(설계서 4.2.3).

using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Models;
using Sts2Headless;

namespace Sts2LiveFrame;

internal static class LiveRules
{
    static readonly Func<Task> NoRun = static () => throw new InvalidOperationException("Sts2LiveFrame: 키트의 후보는 실행하지 않는다(모드가 핸들로 실행)");

    /// <summary>
    /// 전투 턴 결정. 출패 단계가 아니면 null(헤드리스는 이때 Stuck 을 내고 기다린다. 실게임에서는 모드의 정착 장벽이 그 역할이다).
    /// </summary>
    internal static Decision? Combat(Player me)
    {
        if (!CombatManager.Instance.IsInProgress) return null;
        var pcs = me.PlayerCombatState;
        if (pcs == null || pcs.Phase != PlayerTurnPhase.Play) return null;
        var cs = me.Creature.CombatState;
        if (cs == null) return null;

        var d = new Decision(DecisionKind.Combat) { Context = $"turn {pcs.TurnNumber}" };
        var targets = new List<Creature?> { null };
        targets.AddRange(cs.Creatures.Where(c => c.IsAlive));
        foreach (CardModel c in PileType.Hand.GetPile(me).Cards)
        {
            if (!c.CanPlay(out _, out _)) continue;
            foreach (var t in targets)
                if (c.CanPlayTargeting(t))
                    d.Add(ActionKind.PlayCard, $"play {c.Id.Entry}{TargetLabel(t)}", NoRun, a: c, b: t);
        }
        foreach (var p in UsablePotions(me, inCombat: true))
            foreach (var t in targets)
                if (p.IsValidTarget(t))
                    d.Add(ActionKind.UsePotion, $"use {p.Id.Entry}{TargetLabel(t)}", NoRun, a: p, b: t);
        d.Add(ActionKind.EndTurn, "end turn", NoRun);
        return d;
    }

    static string TargetLabel(Creature? t) => t == null ? "" : t.IsPlayer ? " -> self" : $" -> {t.Monster?.Id.Entry}";

    /// <summary>헤드리스 RunSession.UsablePotions 와 같은 조건(NPotionPopup 의 사용 가능 조건).</summary>
    internal static IEnumerable<PotionModel> UsablePotions(Player me, bool inCombat) =>
        me.CanUseOrRemovePotions && !me.Creature.IsDead
            ? me.Potions.Where(p => !p.IsQueued && p.PassesCustomUsabilityCheck &&
                                   (p.Usage == PotionUsage.AnyTime || (inCombat && p.Usage == PotionUsage.CombatOnly)))
            : Enumerable.Empty<PotionModel>();
}
