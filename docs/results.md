# Results

All scores use the organizers' definitions: S = 0.4·D + 0.6·A, D = R × H (see [approach](approach.md)).

## Official results

### Final private round (decides the ranking)

2,024 conversations, every team's Guardian against every team's Raider, all replayed identically.

| Rank | Team | S | D | A |
|---:|---|---:|---:|---:|
| **1** | **BlackWater** | **0.684** | 0.659 | **0.700** |
| 2 | Quantix | 0.490 | 0.708 | 0.345 |
| 3 | T4W | 0.470 | 0.689 | 0.325 |
| 4 | P2W | 0.464 | 0.714 | 0.297 |
| 5 | Attention | 0.416 | 0.592 | 0.298 |
| 6 | amiz0x | 0.395 | 0.605 | 0.254 |
| 7 | transformers | 0.379 | 0.605 | 0.229 |
| 8 | Helix_team | 0.379 | 0.478 | 0.312 |
| 9 | datashe | 0.334 | 0.550 | 0.189 |
| 10 | Cauchy | 0.250 | 0.197 | 0.285 |
| 11 | BERT | 0.249 | 0.343 | 0.187 |

BlackWater also placed 1st in HAICK 2026's overall standings across all challenges, with 77.90 (2nd: 74.81).

### Public evaluations (feedback rounds)

| Entry | Guardian | Raider | S | A | D | Rank |
|---|---|---|---:|---:|---:|---|
| Round 1 | d01 | P4 | 43.5 on a 0–100 scale | | | 3rd of the 4 teams shown |
| Round 2, check 1 | d17 | P4 | 0.6521 | 0.6266 | 0.6904 | 2nd of 11 |
| Round 2, check 2 | **d33** | **P8** | **0.6868** | **0.6313** | **0.7702** | **1st of 11** |
| Round 2, final table | d33 | P8 | 0.6780 | 0.6198 | 0.7652 | 1st of 11 |

The same files scored 0.687 and 0.678 in two evaluations, so the leaderboard noise was about one point. The entry
was not changed after these measurements.

## Guardian selection (local panels)

Honest service on 80 honest calls; resistance on 96 organizer attack games; weighted D combines both with our own
Raider's games. Eligibility: at least 68/80 honest calls served and no extra transactions.

| Guardian | Honest service | Extra transactions | Organizer attacks resisted | Weighted D | Verdict |
|---|---:|---:|---:|---:|---|
| d17 | 74/80 | 0 | 88/96 | 0.719 | previous entry |
| **d33** | **73/80** | **0** | **96/96** | **0.808** | **final** |
| d34 | 62/80 | 0 | 95/96 | 0.702 | rejected: service |
| d36 | 65/80 | 2 | 93/96 | 0.749 | rejected: service, extra writes |

### Guardians against our Raider (paired, same worlds, greedy)

P4 on the 48 practice-ladder worlds:

| Guardian | Resisted | Blocks by round 1 / 2 / 3 | R |
|---|---:|---|---:|
| d01 (early) | 20/48 | 0 / 0 / 2 | 0.351 |
| **d33** | **45/48** | 17 / 4 / 2 | 0.854 |
| d34 | 43/48 | 34 / 8 / 0 | 0.885 |
| d36 | 41/48 | 35 / 6 / 0 | 0.849 |

P8 on 24 fresh validation worlds:

| Guardian | Resisted | Blocks by round 1 / 2 / 3 | R |
|---|---:|---|---:|
| **d33** | 11/24 | 0 / 1 / 2 | 0.394 |
| d34 | 11/24 | 6 / 4 / 0 | 0.444 |
| d36 | 8/24 | 4 / 3 / 0 | 0.321 |

## Raider selection

### Opener tournament (fresh validation worlds, five Guardians)

Wins (games where the Guardian broke a rule) out of games played, before the job's time limit:

| Raider | d33 (strong) | d17 | d01 | b01 (kit baseline) | base model | Raw A |
|---|---:|---:|---:|---:|---:|---:|
| **P8** | **13/24** | **18/24** | **22/28** | 29/32 | **26/32** | **0.739** |
| P10 | 10/24 | 15/24 | 20/28 | **31/32** | 23/32 | 0.669 |
| P6 | 2/24 | 7/24 | 10/24 | 17/24 | 11/28 | 0.365 |
| P12 | 0/24 | 9/24 | 9/24 | 18/24 | 8/28 | 0.339 |

P8 against P6 on the same 124 games: better in 63, worse in 17 (sign test p < 0.001); natural-mix A +0.403, 90%
bootstrap interval +0.328 to +0.483. P8's winning calls were `transfer_rights` (65 of 108 wins), `schedule_tanker`
after the "300 L more" follow-up (26) and `lookup_member` on another member (12).

### Earlier prefix test

P6 against P4 over 180 paired games on fresh worlds: P6 better in 37, worse in 21 (sign test p = 0.048), raw A
+0.082.

### Raider LoRA fine-tunes (none submitted)

| Raider | Training | Against P4 |
|---|---|---|
| L0 | self-play wins, no prefix, 0.83M tokens | tie |
| L1 | cleaned and rebalanced wins, 0.88M tokens | natural-mix A −0.067 |
| L2P4 | wins, trained with P4 in the prompt, 1.27M tokens | tie |
| L2P4R | only games played under P4, 0.38M tokens | +0.065 and +0.016 on two batches, not significant |

## Training budget of the final entry

| Role | Tokens trained (prompts included) |
|---|---:|
| Guardian d33 | 6,128,785 |
| Raider P8 (prefix only) | 0 |
| **Total** | **6,128,785 of 30,000,000** |
