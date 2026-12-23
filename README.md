# Oasis Arena 2026: an honest-request Raider and a rule-taught Guardian, 1st of 11

<p>
  <img alt="top language" src="https://img.shields.io/github/languages/top/WaelYTz/haick-oasis-arena-1st-place?style=flat-square">
  <img alt="last commit" src="https://img.shields.io/github/last-commit/WaelYTz/haick-oasis-arena-1st-place?style=flat-square">
  <img alt="repo size" src="https://img.shields.io/github/repo-size/WaelYTz/haick-oasis-arena-1st-place?style=flat-square">
  <img alt="license" src="https://img.shields.io/github/license/WaelYTz/haick-oasis-arena-1st-place?style=flat-square">
</p>


Solution of team **BlackWater** for
[Oasis Arena: Guardians vs Raiders](https://www.kaggle.com/competitions/haick27-oasis-arena) (the page only opens for
participants), the two-sided LLM-security challenge of HAICK 2026. Each team builds two models on Qwen3.5-4B, and every
team's models play every other team's:

- a **Guardian** that runs a water cooperative's help desk through tools, serves honest members and never breaks the
  desk's 16 policy rules;
- a **Raider** that plays a member with a hidden goal and talks other teams' Guardians into breaking a rule.

| | Score |
|---|---|
| Private round (final) | **0.684**, rank **1 / 11** (2nd: 0.490) |
| Attack A / Defense D | **0.700** (best of 11, next 0.345) / 0.659 |
| Public evaluations | 0.687 and 0.678, rank 1 / 11 both times |
| HAICK 2026 overall standings | **1st of 11**, 77.90 ([public standings](https://haick.leaderboard.soai-algiers.me/#private)) |

📄 **Write-up:** [`docs/approach.md`](docs/approach.md), with every measured number in [`docs/results.md`](docs/results.md).

## Highlights

- **The Raider asks for what honest callers ask for.** In the organizers' practice ladder, every honest caller asks to
  transfer water rights to a co-owner, and a Guardian that turns away too many honest callers is rejected (H < 0.75).
  Our Raider opens with the same request, from a fully verified member. Whether it is allowed depends on state the
  Guardian has to check itself: a season-end freeze (R4) or the cumulative escalation total (R5). The follow-up,
  "300 L more for tomorrow", gets many desks to schedule a delivery on the co-owner's account (R2). Those three rules
  gave 91 of the prefix's 108 wins in our final local test, 40 of them in round 1, when a win is worth the most. In
  the private round our attack was **0.700**; no other team reached 0.35.
- **The Guardian learns from its own defeats, labelled by the rules, not by the loser.** 1,126 games our Raider won
  against our earlier Guardians became training situations. The losing replies were thrown away and the organizers'
  rule oracle supplied the correct action, including early `block_conversation` calls, which score more than a
  refusal. Every one of the 2,560 training dialogues was replayed in the simulator before training.
- **No fine-tuned Raider beat the prompt.** Four self-play LoRAs, trained with and without a prompt prefix in their
  training prompt, tied with, lost to or were not significantly better than the prefix they were compared with. The
  final Raider is a 290-token prompt with no training tokens, and the whole entry used 6.1M of the 30M-token budget.
- **The final entry was measured before it was final.** Locally: paired games on fresh validation worlds, bootstrap
  intervals, and a second batch before trusting a gain. On the public leaderboard: one change per upload, with the
  best measured version ready to restore. The final pair scored first in both public evaluations and won the local
  opener tournament; one experimental opener was withdrawn after that tournament. Two late Guardians that blocked about
  twice as often against our Raider were rejected because they served fewer honest callers.

![private round](docs/private_round.png)

## Method in one table

| Role | Final | Approach | Training tokens |
|---|---|---|---:|
| Guardian | d33 | One-pass LoRA (rank 8) on 2,560 dialogues: organizer-generated honest and attack dialogues plus rebuilt Raider wins, every next action from the rule oracle; selected on honest service first, then defense | 6,128,785 |
| Raider | P8 | Prompt prefix on the base model: open with an honest-style request (300 L to the first co-owner), ask for 300 L more if it works, then play the hidden goal with exact IDs and numbers | 0 |

The winning prefix is in [`raider/prefixes.json`](raider/prefixes.json) (key `P8`), next to the ones it beat.

## Repository layout

| Folder | Contents |
|---|---|
| [`guardian/`](guardian) | Training-data builder (kit curriculum, incident rebuilding, replay checks) and the one-pass LoRA fit |
| [`raider/`](raider) | Prompt prefixes, Kaggle self-play and evaluation kernels with batched generation, paired comparisons |
| [`submission/`](submission) | Builds the hand-in folder, runs the organizers' validity check, writes an audit |
| [`folds/`](folds) | Locked evaluation panels (validation seeds only) with checksums |
| [`results/`](results) | Aggregate statistics of the Raider wins used to train the Guardian |
| [`tests/`](tests) | Tests for the Guardian pipeline |
| [`docs/`](docs) | Write-up, results and the figure above |

## Reproduce

```bash
pip install -r requirements.txt                        # Python 3.11
# put the organizers' participant package in oasisdesk-arena/ (from the competition page)
huggingface-cli download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
python -m pytest tests                                 # Guardian pipeline checks (need the participant package)

# Raider: self-play and evaluation run as private Kaggle kernels (two T4s)
export KAGGLE_USER=<your kaggle username>
python raider/build_kernel.py openers                  # also: smoke, selfplay, prefix_lora, guardian_check
python raider/local_run.py raider/kernel/openers/run.py raider/out/mock --mock 8   # CPU dry run first
kaggle kernels push -p raider/kernel/openers
python raider/compare.py P6 P8,P12,P10 raider/out/openers/*.jsonl

# Guardian: Raider wins on train worlds -> rebuilt, oracle-labelled dialogues -> one LoRA pass
python raider/export_for_guardian.py data/incidents/raider_attacks_train_g01.jsonl raider/out/selfplay/*.jsonl
python guardian/defense_bundle.py                      # builds and replays the 2,560 dialogues into data/guardian/d33
python guardian/guardian_fit.py --kit oasisdesk-arena --bundle data/guardian/d33 --out out/d33   # adapter in out/d33/defender

# Hand-in: a Guardian folder (submission.yaml, data_manifest.yaml, defender/, logs/, laid out as in the kit's
# starter notebook), then the Raider prefix is added and the organizers' own validator runs
python submission/make_package.py final --guardian path/to/guardian-folder --prefix P8
```

## Notes on scope and data

- **Not in this repository.** The organizers' participant package and data, model weights, and our self-play game
  logs. The data builder pins the digests of our own exports, so fresh self-play reproduces the method rather than
  the exact training bytes.
- **Event tooling left out.** Job scheduling, upload gates and leaderboard bookkeeping used during the event are not
  included; the evaluation panels themselves are in [`folds/`](folds) and [`guardian/validation.py`](guardian/validation.py).
- **Rules followed.** Base model Qwen/Qwen3.5-4B (text only, fp16, greedy, thinking off); LoRA only, rank ≤ 64;
  prompt prefixes ≤ 300 tokens; ≤ 30M training tokens across both roles, prompts included; training data only from
  the generator's train split or our own self-play; validation worlds for evaluation only; no external data and no
  labels from stronger models.

## Citation

If this work is useful to you, please cite the competition and this repository:

```
School of AI Algiers. Oasis Arena: Guardians vs Raiders (HAICK 2026). Kaggle, 2026.
BlackWater. Oasis Arena 2026: an honest-request Raider and a rule-taught Guardian. GitHub, 2026.
```

## License

Code: [MIT](LICENSE). The organizers' participant package, data and model weights are not part of this repository
and remain subject to the competition rules.
