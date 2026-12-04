# Game update v0.114.0 (branch `game-v0.114.0`)

Game build: Steam `release_info.json` commit `a7b9a9c0`, built 2026-11-25 01:08 UTC. Files were copied from the local Steam install to `~/.local/share/sls2/game/v0.114.0/` (DLLs + `res/localization`). `sts2.dll` was decompiled with the same ilspycmd for v0.113.1 and v0.114.0, and the two trees were diffed. The impact report is [`zh/游戏更新v0.114.0/影响评估.md`](../zh/游戏更新v0.114.0/影响评估.md).

## 1. What changed in the game

- **Mostly a Fool balance patch.**
  - New cards: Optimism and Twin Shot (replaces Rapid Shot).
  - `FreeCardPower` was removed.
  - 48 Fool cards changed cost, rarity, values or effects. The larger effect changes:
    - Arrow Stab now gives Aim instead of fetching a Shoot card.
    - Trick Shot draws cards instead of returning to hand.
    - Florescence transforms a card in hand into The Shot, which now deals a flat 20 damage.
    - Recall no longer puts a card on top of the draw pile.
    - Wah Ki no longer gives next-turn energy and draw. It now puts a discard-pile card on top of the draw pile.
    - Tune now upgrades cards on the first Ki card of the turn, instead of giving a free card.
    - Mythic Form no longer upgrades the tarot cards.
    - Growth changed: it now gains block and transforms a Sadness into a copy of itself.
    - Punch of Joy changed: it now transforms Cards-many Sadness.
    - Vitriol now adds 2 Sadness.
    - The Fool tarot no longer picks unplayable cards.
  - Quietus no longer destroys arrows: `ArrowStatus.Destroyed` and `ArrowSlot.DestroyAfterImpaled` are gone. Melody flags now count from play start.
- **Engine-level refactors.**
  - `Creature.LoseHpInternal` returns `HpLossResult`.
  - A new `Hook.BeforeActEntered` hook was added.
  - Monster death handling now removes powers after death.
  - `TreasureRoomRelicSynchronizer` moved to round indices. This only matters for multi-round chests, which only Blitz uses.
  - Hard To Kill now caps HP loss rather than damage.
  - Happy Flower now triggers earlier in the turn.
- Everything else is UI, saves, the AutoSlay scenario runner and the console.

## 2. Engine changes

The headless engine runs the game's own `sts2.dll`, so game rules follow automatically. What needed changing was the code that restates game rules in the observation encoder.

| Change | Fix |
|---|---|
| `ArrowStatus.Destroyed` removed | Fool combat-stat 4 (destroyed arrows) is kept as a slot and is always 0 |
| `MelodyCmd.MelodyCardsPlayedThisTurn` removed | Re-implemented in `Fool.cs` with the v0.113.1 definition |
| `FreeCardPower` removed | Dropped from the free-play checks in `Gains26.cs` |
| Quietus no longer destroys the first impaling arrow | `ArrowsOut` always adds the shot arrow |
| Trick Shot draws `Cards` per successful shot | Format 26/27 and 29 card gains |
| Arrow Stab no longer fetches a Shoot card | Removed from card gains |
| Florescence transforms instead of generating | Removed from card gains |
| Vitriol adds `Cards` Sadness | Card gains and the Sadness count |
| Optimism (new): exhaust the Sadness in hand, draw that many | Added to card gains |
| The Fool tarot only auto-plays playable cards | Auto-play hand delta |

- The vocabulary grew 2,557 → 2,559 (`CARD.OPTIMISM`, `CARD.TWIN_SHOT`). It is append-only, and there are no new aliases: Twin Shot has different numbers and rarity from Rapid Shot.
- The catalog is exported to `engine/catalog/v0.114.0/`.
- When the v5 checkpoint loads, its content prior aligns 1,190 of 1,196 columns by name. 6 new columns are zero-filled and 5 old columns are dropped.

## 3. Checks

- **Selfcheck:** 182 registered members including 60 patches, 0 missing. 0 out-of-vocabulary keys. Six-character smoke runs had 0 exceptions and 0 stuck runs. This held locally and on the 4090 pod.
- **`obs_v24_check combats` (200 Fool fights, 5,865 format-27 frames):** every consistency check agrees:
  - arrow conservation;
  - impaled counts;
  - zero preview with no arrow;
  - shots counted after Shoot cards;
  - no HP or block change when a Shoot card is played with no arrow;
  - melody flags.

## 4. Evaluation (RTX 4090 pod, greedy, A10, RV1 seeds)

Both rows below were played on the same seeds. On a new version the same seed generates a different run.

| Run | Seeds | v0.113.1 wins | v0.114.0 wins |
|---|---|---|---|
| Fool v5 (`fool_ema_v24181`), format 27 | first 500 | 307 (61.4%) | **126 (25.2%)** |
| Ironclad v6 (`ironclad_ema_v24782`), format 28 (control) | first 200 | 140 (70.0%) | 145 (72.5%) |

- **Fool, v0.114.0:**
  - 0 stuck runs and 0 engine errors; mean floor 41.0 (44.7 on v0.113.1).
  - Losses by place: Act-3 boss 194, Act-2 boss 66, Act-1 boss 53, elites 50, normal fights 11.
  - Losses by act: Act 1 62 (40 on v0.113.1), Act 2 96 (37), Act 3 216 (116).
- **Control:** the Ironclad, whose content barely changed, plays at the same level on both versions. 189 of its 200 runs end on the same floor. This makes an engine-side regression unlikely.
- **Interpretation:** the Fool's drop comes from the balance patch, combined with a network trained on v0.113.1. Its card choices and its value estimates assume the old card effects and numbers, and the two new cards have zero embeddings. Recovering the Fool needs fine-tuning on v0.114.0.

Per-seed results: `results/fool_v0.114.0_RV1/`.
