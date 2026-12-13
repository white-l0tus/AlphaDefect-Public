using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;

namespace Sts2Headless;

/// <summary>v0.114.0 与 v0.115.0 之间签名不同的游戏接口（编译期分支 STS2_V0115，见 engine/Directory.Build.targets）。</summary>
public static class BuildCompat
{
    /// <summary>
    /// 实际掉血会经过的全部掉血钩子（Hook.ModifyHpLost，HpLossHookPhase.All）。v0.115.0 多一个 DamagePreviewTiming 参数：
    /// 这里算的是出牌、挨打的实际结果，传 None（同 CreatureCmd.Damage；目前只有 Poison 会让硬化外壳不扣本回合已受的量）。
    /// </summary>
    public static decimal ModifyHpLost(IRunState runState, ICombatState? cs, Creature target, decimal amount, ValueProp props, Creature? dealer, CardModel? card)
    {
#if STS2_V0115
        return Hook.ModifyHpLost(runState, cs, target, amount, props, dealer, card, DamagePreviewTiming.None, HpLossHookPhase.All, out _);
#else
        return Hook.ModifyHpLost(runState, cs, target, amount, props, dealer, card, HpLossHookPhase.All, out _);
#endif
    }
}
