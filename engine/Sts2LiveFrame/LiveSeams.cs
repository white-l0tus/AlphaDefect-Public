// 실게임 접합부 (설계서 4.2.4, 부록 B).
//
// 링크 컴파일되는 관측 인코더(Obs/**, Observation.cs)가 참조하는 헤드리스 전용 타입을 같은 이름·같은 네임스페이스(Sts2Headless)로
// 다시 정의한다. 인코더가 읽는 멤버만 둔다 — 인코더가 새 멤버를 쓰기 시작하면 이 프로젝트의 컴파일이 깨져서 드러나야 하므로,
// 헤드리스 타입의 나머지 표면(실행 함수, 흐름 제어)은 일부러 옮기지 않는다.
//
// Wave 2: 비전투 접합부(선택 화면, 보상 묶음, 수정구)는 LiveSession 이 모드가 넘긴 LiveContext 로 포착 한 번 동안만 채운다
// (LiveSession.ApplySeams / ClearSeams). 휴식 회복 예측(RestHealInfo)과 지도 이동 가능 노드(RunSessionMap)는 헤드리스와 같은
// 소스(DecisionRules.cs)를 링크하므로 여기 두지 않는다.

using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

/// <summary>
/// 헤드리스 <c>RunSession</c> 의 실게임 대체. 인코더는 정적 <see cref="State"/> 와 인스턴스 멤버 몇 개만 읽는다.
/// 인스턴스는 키트(<c>LiveSession</c>)가 런마다 하나 만든다.
/// </summary>
public sealed class RunSession
{
    /// <summary>현재 런 상태. 헤드리스와 같은 호출(설계서 부록 B).</summary>
    public static RunState State => RunManager.Instance.DebugOnlyGetState()!;

    /// <summary>헤더 13: 이번 런에서 키트가 포착한 결정 수(헤드리스는 실행한 결정 수). 모델 입력인지는 W0-4 에서 확인한다.</summary>
    public int Steps { get; internal set; }

    /// <summary>헤더 5. Wave 0 은 게임 종료 프레임을 포착하지 않으므로 항상 거짓.</summary>
    public bool IsVictory => false;

    /// <summary>실게임은 언제나 정규 런(전투 연습 모드 없음).</summary>
    public bool CombatOnly => false;

    /// <summary>대기 중인 카드 선택(전투 중·비전투 선택 화면). 카드 선택 포착 동안만 채운다.</summary>
    internal PendingCardChoice? Selecting { get; set; }

    /// <summary>선택 화면에서 이미 고른 카드의 <see cref="PendingCardChoice.Options"/> 인덱스.</summary>
    internal IReadOnlyList<int> SelectedIndices { get; set; } = Array.Empty<int>();
}

/// <summary>
/// 선택 화면의 용도(헤드리스 AgentCardSelector.cs 의 같은 이름 레코드와 같은 모양). 실게임은 모드의 CardSelectContextPatch 가
/// 엿보는 값 + 선택 명령의 메서드 이름으로 채운다(Wave 2).
/// </summary>
public sealed record SelectInfo(string? PromptTable, string? PromptKey, string Method, EnchantmentModel? Enchantment,
    AbstractModel? Source = null);

/// <summary>"여러 장 중 min..max 장 고르기" 한 번(헤드리스와 같은 모양, 실행용 TaskCompletionSource 없음).</summary>
public sealed class PendingCardChoice(IReadOnlyList<CardModel> options, int min, int max, bool cancelable, SelectInfo? info = null)
{
    public SelectInfo? Info { get; } = info;
    public IReadOnlyList<CardModel> Options { get; } = options;
    public int Min { get; } = min;
    public int Max { get; } = max;
    public bool Cancelable { get; } = cancelable;
}

/// <summary>
/// 헤드리스 AgentCardSelector 중 인코더가 읽는 것: 사용 중인 포션(포션이 연 선택 화면의 출처). 키트의 포션 사용 전후 패치가
/// 기록하고(헤드리스 HeadlessFixes 와 같은 시점), 모드가 LiveContext.UsingPotion 을 넣으면 그 포착 동안은 그 값을 쓴다.
/// </summary>
public static class AgentCardSelector
{
    static PotionModel? _tracked, _override;
    static bool _overridden;

    public static PotionModel? UsingPotion => _overridden ? _override : _tracked;

    /// <summary>포션 사용 전후 패치(LivePatches)가 부른다.</summary>
    internal static void Track(PotionModel? p) => _tracked = p;
    internal static PotionModel? Tracked => _tracked;

    internal static void Override(PotionModel? p, bool clear = false)
    {
        _overridden = !clear;
        _override = clear ? null : p;
    }
}

/// <summary>헤드리스 FakeScreens 중 인코더가 읽는 것: 열린 수정구 미니게임(모드가 LiveContext.Minigame 으로 넘긴다).</summary>
public static class FakeScreens
{
    public static MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame? CrystalSphere { get; internal set; }
}

/// <summary>헤드리스 UiFlows 중 인코더가 읽는 것: 이번 프로세스에서 이긴 전투 수(헤더 12). 키트가 CombatManager.CombatWon 으로 센다.</summary>
public static class UiFlows
{
    public static int CombatsWon { get; internal set; }
}

/// <summary>보상 화면의 선택 한 번(헤드리스 RewardsFlow.cs 의 PendingRewards 와 같은 계산, 실행 함수 없음).</summary>
public sealed class PendingRewards(RewardsSet set, IReadOnlySet<Reward> attempted)
{
    public RewardsSet Set { get; } = set;
    public IReadOnlySet<Reward> Attempted { get; } = attempted;
    public List<Reward> Available => Set.Rewards
        .Where(r => !r.SuccessfullySelected && !Attempted.Contains(r))
        .Where(r => r is not PotionReward || Set.Player.HasOpenPotionSlots)
        .ToList();
    public bool IsTerminal => Set.Room is CombatRoom;
}

/// <summary>
/// 헤드리스 RewardsFlow 중 인코더가 읽는 보상 묶음 뷰(헤더 30, 카드 보상 구역). 실게임은 모드가 NRewardsScreen 의 보상 묶음과
/// 건너뛴 버튼 목록을 LiveContext(RewardSet · RewardAttempted · ActiveReward)로 넘긴다(AlphaDefectBlock.Rewards 가 지금 읽는 객체와 같다).
/// </summary>
public static class RewardsFlow
{
    public static PendingRewards? Pending { get; internal set; }
    public static RewardsSet? ActiveSet { get; internal set; }
    public static Reward? ActiveChoice { get; internal set; }
    public static IReadOnlySet<Reward>? ActiveAttempted { get; internal set; }

    /// <summary>헤드리스와 같은 본문(DecisionRules.Unclaimed).</summary>
    public static IEnumerable<Reward> Unclaimed(RewardsSet set, IReadOnlySet<Reward>? attempted, Reward? except) => DecisionRules.Unclaimed(set, attempted, except);

    internal static void Set(PendingRewards? pending, RewardsSet? activeSet, Reward? activeChoice, IReadOnlySet<Reward>? activeAttempted)
    {
        Pending = pending; ActiveSet = activeSet; ActiveChoice = activeChoice; ActiveAttempted = activeAttempted;
    }

    internal static void Reset() { Pending = null; ActiveSet = null; ActiveChoice = null; ActiveAttempted = null; }
}
