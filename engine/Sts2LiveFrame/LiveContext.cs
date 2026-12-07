// 모드가 채우는 결정 문맥 (설계서 4.2.1, 부록 B·C, Wave 2 W2-2).
//
// 모드 본체는 이 어셈블리를 컴파일 참조하지 않고 리플렉션으로 다룬다(FrameLane.cs). 그래서 바인딩 규칙을 단순하게 둔다:
//   - new LiveContext() 로 만들고, 공개 속성(모두 get/set)을 PropertyInfo.SetValue 로 채운다. 게임 객체는 같은 프로세스의 실제 객체를 그대로 넣는다.
//   - Screen 은 LiveScreen 열거형이다. 리플렉션에서는 Enum.Parse(kitAsm.GetType("Sts2LiveFrame.LiveScreen"), "CardSelect") 또는 정수 값.
//   - 넣지 않은 속성은 키트가 게임 상태(동기화기)에서 직접 읽는다(아래 표의 "기본"). 화면 노드(Godot)만 아는 값은 모드가 넣어야 한다.
//
// | Screen        | 모드가 넣는 것(필수 *)                                                     | 키트 기본                                         |
// | :------------ | :------------------------------------------------------------------------- | :------------------------------------------------ |
// | Combat        | 없음(LiveContext.Combat 을 그대로 써도 된다)                                | Player 에서 손패·생물·포션                          |
// | CardSelect    | SelectOptions*, SelectMin, SelectMax, SelectCancelable, SelectedIndices,     | UsingPotion = 키트의 포션 사용 전후 패치 값          |
// |               | SelectPromptTable/Key, SelectMethod, SelectEnchantment, SelectSource,       |                                                   |
// |               | SelectCancelUsed(이 방에서 선택 취소를 이미 한 번 썼는가), UsingPotion       |                                                   |
// | CardReward    | RewardCards*, RewardAlternatives; 보상 화면에서 연 것이면 RewardSet,        |                                                   |
// |               | RewardAttempted, ActiveReward                                               |                                                   |
// | Bundle        | Bundles*                                                                    |                                                   |
// | Rewards       | RewardSet*, RewardAttempted(이미 받았거나 열었다가 닫은 보상)               | 금화·부작용 없는 유물은 Auto(TakeReward)로 답한다  |
// | CrystalSphere | Minigame*                                                                   |                                                   |
// | Event         | (Event)                                                                     | EventSynchronizer.GetLocalEvent()                 |
// | Rest          | (RestOptions), (RestChosen), (RestFailed)                                   | RestSiteSynchronizer.GetLocalOptions() + 키트 추적 |
// | Shop          | ShopFailed(이번 방문에서 구매가 실패·취소된 항목), (Inventory)              | MerchantSynchronizer.GetLocalInventory(), 가짜 상인 자동 판별 |
// | Treasure      | (Relics), ChestOpened                                                       | TreasureRoomRelicSynchronizer.CurrentRelics       |
// | Map           | 없음                                                                        | 갈 수 있는 노드 + 전투 밖 포션 사용                 |
//
// 보상 묶음 뷰(RewardSet·RewardAttempted·ActiveReward)는 화면과 무관하게, 보상 화면에서 무언가를 받는 도중에 열린 화면이면 함께 넣는다
// (예: 유물 보상이 연 카드 선택). 헤드리스 RewardsFlow 의 ActiveSet / ActiveChoice / ActiveAttempted 에 해당한다.

using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;

namespace Sts2LiveFrame;

/// <summary>결정 종류(설계서 W2 절편 ①–⑩ + 전투 턴). 값은 추가만 한다.</summary>
public enum LiveScreen
{
    /// <summary>전투 턴(출패 단계).</summary>
    Combat = 0,
    /// <summary>① 카드 선택(전투 중 손 선택·격자 선택·3택, 비전투 덱 선택). 헤드리스 DecisionKind.CardSelect.</summary>
    CardSelect = 1,
    /// <summary>② 카드 보상.</summary>
    CardReward = 2,
    /// <summary>⑧ 카드 묶음.</summary>
    Bundle = 3,
    /// <summary>⑩ 보상 화면.</summary>
    Rewards = 4,
    /// <summary>⑨ 수정구 미니게임. 헤드리스 DecisionKind.Minigame.</summary>
    CrystalSphere = 5,
    /// <summary>⑤ 이벤트.</summary>
    Event = 6,
    /// <summary>④ 휴식. 헤드리스 DecisionKind.RestSite.</summary>
    Rest = 7,
    /// <summary>⑥ 상점(가짜 상인 포함)과 제거 구매.</summary>
    Shop = 8,
    /// <summary>⑦ 보물 방 유물 선택.</summary>
    Treasure = 9,
    /// <summary>③ 지도(전투 밖 포션 사용 use_potion_ooc 포함).</summary>
    Map = 10,
}

/// <summary>
/// 모드가 채우는 결정 문맥. 전투 턴에는 비어 있다(키트가 Player 에서 직접 읽는다). 화면 결정에는 모드의 화면 기술자가
/// 이미 찾아 둔 모델 객체(대기 중인 선택, 보상 묶음, 미니게임 ...)가 들어간다(설계서 부록 C). 파일 머리말의 표를 본다.
/// </summary>
public sealed class LiveContext
{
    /// <summary>전투 턴 문맥(공유 인스턴스, 수정하지 않는다). 키트는 이 인스턴스를 받으면 다른 속성을 보지 않고 전투 턴으로 다룬다.</summary>
    public static readonly LiveContext Combat = new();

    public LiveScreen Screen { get; set; } = LiveScreen.Combat;

    // ---- ① 카드 선택 (헤드리스 PendingCardChoice + RunSession.SelectedIndices + SelectInfo)
    /// <summary>선택지 카드(화면에 놓인 순서 그대로). 핸들의 Slot 이 이 목록의 인덱스다.</summary>
    public IReadOnlyList<CardModel>? SelectOptions { get; set; }
    /// <summary>최소·최대 장수(선택 명령의 CardSelectorPrefs 값 그대로; 키트가 선택지 수로 자른다).</summary>
    public int SelectMin { get; set; }
    public int SelectMax { get; set; }
    /// <summary>화면에 닫기(취소) 버튼이 있는가(CardSelectorPrefs.Cancelable).</summary>
    public bool SelectCancelable { get; set; }
    /// <summary>이미 고른 카드의 SelectOptions 인덱스(고른 순서).</summary>
    public IReadOnlyList<int>? SelectedIndices { get; set; }
    /// <summary>선택 화면 안내문(CardSelectorPrefs.Prompt 의 LocTable / LocEntryKey).</summary>
    public string? SelectPromptTable { get; set; }
    public string? SelectPromptKey { get; set; }
    /// <summary>선택을 연 CardSelectCmd 메서드 이름("FromHand", "FromDeckForUpgrade", "FromChooseACardScreen" ...). null 이면 SelectInfo 없음.</summary>
    public string? SelectMethod { get; set; }
    /// <summary>인챈트 선택이면 붙일 인챈트.</summary>
    public EnchantmentModel? SelectEnchantment { get; set; }
    /// <summary>선택 명령의 source 인자(선택을 연 카드·파워·유물).</summary>
    public AbstractModel? SelectSource { get; set; }
    /// <summary>
    /// 이 방에서 카드 선택 취소를 이미 한 번 썼는가(학습 호스트의 "방당 취소 1회" 규칙). 참이면 취소 후보를 내지 않는다.
    /// 모드가 취소 핸들을 실행했을 때 방(RunState.CurrentRoom)과 함께 기억해 두었다가 넣는다.
    /// </summary>
    public bool SelectCancelUsed { get; set; }
    /// <summary>사용 중인 포션(포션이 연 선택 화면의 출처). null 이면 키트의 포션 사용 전후 패치가 기록한 값.</summary>
    public PotionModel? UsingPotion { get; set; }

    // ---- ② 카드 보상
    /// <summary>보상 카드(화면 순서). 핸들의 Slot 이 이 인덱스다.</summary>
    public IReadOnlyList<CardModel>? RewardCards { get; set; }
    /// <summary>대체 선택지(건너뛰기, 다시 뽑기 ...). 핸들의 Slot = RewardCards.Count + 이 목록의 인덱스, Key = 어휘 키.</summary>
    public IReadOnlyList<CardRewardAlternative>? RewardAlternatives { get; set; }

    // ---- ⑩ 보상 화면 / 보상 묶음 뷰
    /// <summary>보상 화면의 보상 묶음(NRewardsScreen 의 RewardsSet).</summary>
    public RewardsSet? RewardSet { get; set; }
    /// <summary>이 묶음에서 이미 받았거나, 열었다가 닫은(건너뛴) 보상. 받은 보상은 SuccessfullySelected 로도 걸러진다.</summary>
    public IEnumerable<Reward>? RewardAttempted { get; set; }
    /// <summary>지금 열려 있는 보상(카드 보상 화면이나, 유물 보상이 연 선택 화면). Rewards 화면 자체에서는 null.</summary>
    public Reward? ActiveReward { get; set; }

    // ---- ⑧ 카드 묶음
    public IReadOnlyList<IReadOnlyList<CardModel>>? Bundles { get; set; }

    // ---- ⑨ 수정구
    public CrystalSphereMinigame? Minigame { get; set; }

    // ---- ⑤ 이벤트
    /// <summary>null 이면 EventSynchronizer.GetLocalEvent().</summary>
    public EventModel? Event { get; set; }

    // ---- ④ 휴식
    /// <summary>null 이면 RestSiteSynchronizer.GetLocalOptions().</summary>
    public IReadOnlyList<RestSiteOption>? RestOptions { get; set; }
    /// <summary>이 방에서 휴식 선택지를 이미 성공적으로 골랐는가. null 이면 키트 추적값(RestSiteSynchronizer.AfterPlayerOptionChosen).</summary>
    public bool? RestChosen { get; set; }
    /// <summary>이 방에서 실행이 실패한 휴식 선택지(키트 추적값과 합친다).</summary>
    public IEnumerable<object>? RestFailed { get; set; }

    // ---- ⑥ 상점
    /// <summary>null 이면 MerchantSynchronizer.GetLocalInventory() (가짜 상인 이벤트면 그 재고).</summary>
    public MerchantInventory? Inventory { get; set; }
    /// <summary>이번 방문에서 구매가 실패했거나 취소된 항목(MerchantEntry; 제거 서비스 취소 포함). 구매가 한 번 성공하면 모드가 비운다.</summary>
    public IEnumerable<object>? ShopFailed { get; set; }

    // ---- ⑦ 보물
    /// <summary>null 이면 TreasureRoomRelicSynchronizer.CurrentRelics.</summary>
    public IReadOnlyList<RelicModel>? Relics { get; set; }
    /// <summary>상자가 열려 있는가. 거짓이면 키트는 Auto(OpenChest)로 답한다(상자 열기는 모드 로컬 조작).</summary>
    public bool ChestOpened { get; set; } = true;
}
