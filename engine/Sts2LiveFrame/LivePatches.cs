// 키트가 게임에 붙이는 기록 전용 훅 (설계서 4.2.4, 부록 B).
//
// 전부 게임 상태를 바꾸지 않는 관측용이다.
//   - Observation.DrawTop: 알려진 뽑을 카드 더미 상단 추적(포맷 20 이상의 구역 16–18). 헤드리스와 같은 패치 코드(Regent.cs)를 그대로 설치한다.
//     전투 도중에 설치되면 그 전투는 추적이 불완전하므로 FrameMeta.DrawTop = "partial" 로 표시한다.
//   - UiFlows.CombatsWon: CombatManager.CombatWon 이벤트 구독으로 센다(헤더 12).
//   - AgentCardSelector.UsingPotion(포션이 연 선택 화면의 출처): 카드 선택 프레임이 생기는 Wave 2 에서 설치한다. W0 에서는 대상 메서드가
//     게임에 있는지만 GameCompat 에 등록해 자가 진단에 포함한다.

using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Rooms;
using Sts2Headless;

namespace Sts2LiveFrame;

internal static class LivePatches
{
    static Harmony? _harmony;
    static bool _subscribed;
    /// <summary>패치 설치 시점에 진행 중이던 전투(그 전투의 DrawTop 추적은 불완전).</summary>
    internal static CombatId? PartialCombat { get; private set; }

    internal static void Install(string harmonyId)
    {
        if (_harmony != null) return;
        var h = new Harmony(harmonyId);
        _harmony = h;
        PartialCombat = CombatManager.Instance.IsInProgress ? CombatManager.Instance.CurrentCombatId : null;
        Observation.DrawTop.Install(h);

        // Wave 2 에서 설치할 패치 대상: 지금은 존재 확인만(자가 진단 보고에 포함)
        GameCompat.Method(typeof(MegaCrit.Sts2.Core.Models.PotionModel), nameof(MegaCrit.Sts2.Core.Models.PotionModel.OnUseWrapper),
            "선택 화면 출처: 사용 중인 포션(AgentCardSelector.UsingPotion, Wave 2)");

        CombatManager.Instance.CombatWon += OnCombatWon;
        _subscribed = true;
    }

    internal static void Uninstall()
    {
        try { _harmony?.UnpatchAll(_harmony.Id); } catch { }
        _harmony = null;
        if (_subscribed)
        {
            try { CombatManager.Instance.CombatWon -= OnCombatWon; } catch { }
            _subscribed = false;
        }
    }

    static void OnCombatWon(CombatRoom _) => UiFlows.CombatsWon++;

    /// <summary>지금 전투의 DrawTop 추적 상태: "full" / "partial"(전투 도중 설치) / "none"(전투 밖).</summary>
    internal static string DrawTopState()
    {
        var cm = CombatManager.Instance;
        if (!cm.IsInProgress) return "none";
        return PartialCombat is { } p && cm.CurrentCombatId == p ? "partial" : "full";
    }
}
