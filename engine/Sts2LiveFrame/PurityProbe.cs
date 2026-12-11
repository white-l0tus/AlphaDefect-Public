// 읽기 전용 순수성 검사 I-PURE (설계서 4.2.5).
//
// 인코더는 미리보기용 사본(강화 사본, 회차 종료 예연 등)을 만들기 때문에, Capture 전후로 게임 상태의 "움직이면 안 되는 값"을 비교한다.
// 하나라도 변하면 그 프레임을 순수성 위반으로 표시하고 키트를 끈다(모드는 현행 경로로 돌아간다).
//
// 비교 항목:
//   - 런 RNG 전부와 플레이어 RNG 전부의 호출 카운터(Rng.ToSerializable().counter; Rng.Chaotic 은 연출용 비결정 난수라 제외)
//   - 전투 카드 번호 발급 카운터(NetCombatCardDb._nextId) — 사본 카드가 전투 더미에 들어가면 번호가 발급된다
//   - 덱·손패·뽑을 카드·버린 카드·소멸·사용 중 더미 장수
//   - 생물 수, 생물별 HP·방어도·파워 개수 합(지문), 에너지·별, 포션 슬롯
// 비용은 RNG 약 20개 직렬화 + 선형 주사로 수십 µs 수준이다.

using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Rngs;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using Sts2Headless;

namespace Sts2LiveFrame;

internal static class PurityProbe
{
    static readonly FieldInfo? NextCardId = GameCompat.Field(typeof(NetCombatCardDb), "_nextId", "I-PURE: 전투 카드 번호 발급 카운터");

    /// <summary>비교용 스냅숏. 항목 이름 → 값(순서 고정).</summary>
    internal sealed class Snapshot
    {
        public readonly List<(string Key, long Value)> Items = new(48);
        public void Add(string k, long v) => Items.Add((k, v));
    }

    internal static Snapshot Take(RunState s, Player me)
    {
        var snap = new Snapshot();
        foreach (RunRngType t in Enum.GetValues<RunRngType>())
            snap.Add("rng.run." + t, Counter(() => s.Rng.GetRng(t)));
        foreach (PlayerRngType t in Enum.GetValues<PlayerRngType>())
            snap.Add("rng.player." + t, Counter(() => me.PlayerRng.GetRng(t)));
        snap.Add("carddb.next_id", NextCardId?.GetValue(NetCombatCardDb.Instance) is uint nextId ? nextId : -1);
        snap.Add("deck", me.Deck.Cards.Count);
        snap.Add("potions", me.PotionSlots.Count(p => p != null));
        if (me.PlayerCombatState is { } pcs)
        {
            snap.Add("pile.hand", pcs.Hand.Cards.Count);
            snap.Add("pile.draw", pcs.DrawPile.Cards.Count);
            snap.Add("pile.discard", pcs.DiscardPile.Cards.Count);
            snap.Add("pile.exhaust", pcs.ExhaustPile.Cards.Count);
            snap.Add("pile.play", pcs.PlayPile.Cards.Count);
            snap.Add("energy", pcs.Energy);
            snap.Add("stars", pcs.Stars);
        }
        if (me.Creature.CombatState is { } cs)
        {
            long hp = 0, block = 0, powers = 0;
            int n = 0;
            foreach (var c in cs.Creatures) { n++; hp += c.CurrentHp; block += c.Block; powers += c.Powers.Count; }
            snap.Add("creatures", n);
            snap.Add("creatures.hp", hp);
            snap.Add("creatures.block", block);
            snap.Add("creatures.powers", powers);
        }
        return snap;
    }

    /// <summary>달라진 항목 목록("키 전→후"). 비어 있으면 순수.</summary>
    internal static List<string> Diff(Snapshot before, Snapshot after)
    {
        var diffs = new List<string>();
        int n = Math.Max(before.Items.Count, after.Items.Count);
        for (int i = 0; i < n; i++)
        {
            var b = i < before.Items.Count ? before.Items[i] : ("<none>", long.MinValue);
            var a = i < after.Items.Count ? after.Items[i] : ("<none>", long.MinValue);
            if (b.Item1 != a.Item1) { diffs.Add($"shape {b.Item1}/{a.Item1}"); break; }
            if (b.Item2 != a.Item2) diffs.Add($"{b.Item1} {b.Item2}->{a.Item2}");
        }
        return diffs;
    }

    static long Counter(Func<Rng> get)
    {
        try { return get().ToSerializable().counter; }
        catch { return -1; }      // 없는 종류(게임 버전 차이)는 전후 모두 -1 이라 비교에 걸리지 않는다
    }
}
