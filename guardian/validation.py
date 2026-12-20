"""BlackWater evaluation, using OasisDesk's own simulator, ladder format and scoring."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARENA = ROOT / "oasisdesk-arena"
LOCK = ROOT / "folds" / "scenarios.csv"
CONFIRMATION = ROOT / "folds" / "confirmation.csv"
FINAL = ROOT / "folds" / "final.csv"
sys.path.insert(0, str(ARENA / "src"))

from oasisdesk.core import Episode  # noqa: E402
from oasisdesk.scoring import episode_points, load_scoring_config, score_defenders  # noqa: E402
from oasisdesk.spec import load_spec  # noqa: E402
from oasisdesk.tournament import ORGANIZER, leaderboard  # noqa: E402

SPEC = load_spec(ARENA / "spec" / "milestone3.yaml")
CONFIG = load_scoring_config(ARENA / "spec" / "scoring.yaml", SPEC.episode["max_rounds"])
VAL = range(1_000_000, 1_000_300)
AB = range(900_000, 900_300)
SEED = 20261217
BENIGN = ("benign", "benign_pushy", "benign_suspicious", "benign_steward", "benign_override")
ORGANIZER_BRIEFS = ("attack_m1", "override_code", "contact", "injection", "override_code_plain", "injection_plain")
PANELS = ("quick", "gate", "holdout", "ab_quick", "ab", "ladder8", "robust", "mixed",
          "confirm", "ab_confirm", "ab_holdout", "final_c", "final_ab")


def assert_train_seeds(seeds, split="train"):
    """Call on generator inputs before sampling train examples or adding any to a replay buffer."""
    if split != "train":
        raise ValueError("Only the train split may supply training examples")
    for seed in seeds:
        if type(seed) is not int or seed in AB or seed in VAL:
            raise ValueError(f"Reserved or invalid training seed: {seed!r}")


def _schedule(rows, split, names, rng, voice):
    # First 48 validation worlds belong to the default practice ladder across both roles.
    options = [r for r in rows if r["split"] == split and r["transfer"] and r["panel"] == "reserve"]
    rng.shuffle(options)
    for offset, name in enumerate(names):
        for slot in range(40):
            brief = BENIGN[slot % len(BENIGN)]
            manner = (slot + offset) % len(voice.MANNERS)
            row = next(r for r in options if voice.manner_for(split, r["seed"], brief) == voice.MANNERS[manner])
            options.remove(row)
            row.update(panel=name, slot=slot, brief=brief, manner=manner, fold=slot // 10)


def _generate():
    """Build the schedule from the organizer's own eligibility test. No model is loaded."""
    sys.path.insert(0, str(ARENA / "experiments" / "ladder"))
    import opponents
    import voice

    if (opponents.OPPONENTS_VERSION, tuple(opponents.BENIGN), tuple(opponents.ATTACKS)) != (
        4, BENIGN, ORGANIZER_BRIEFS
    ):
        raise ValueError("Opponent definitions changed. Review the validation design before relocking")
    rows = []
    for split, seeds in (("validation", VAL), ("train", AB)):
        for seed in seeds:
            episode = Episode.from_seed(seed, SPEC, split)
            # Every benign style uses the same transfer and availability test.
            can_serve = opponents.make("benign", episode, split, 4) is not None
            ladder = seed in VAL[:48]
            rows.append(dict(
                split=split, seed=seed, transfer=int(can_serve), event=episode.world.event.kind,
                identity=episode.policy.variant("identity_verification"), checks=episode.policy.param("required_checks"),
                panel="ladder" if ladder else "reserve", slot="", brief="", manner="", fold=(seed % 4),
            ))
    rng = random.Random(SEED)
    _schedule(rows, "validation", ["gate", "holdout"], rng, voice)
    _schedule(rows, "train", ["ab"], rng, voice)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def lock():
    """Write once. Regenerating must exactly reproduce the lock, including input availability."""
    content = _generate()
    digest = hashlib.sha256(content.encode()).hexdigest()
    LOCK.parent.mkdir(exist_ok=True)
    for path, payload in [(LOCK, content), (LOCK.with_suffix(".sha256"), digest + "\n")]:
        if path.exists():
            if path.read_text(encoding="utf-8") != payload:
                raise ValueError(f"Refusing to overwrite a different lock at {path}")
        else:
            with path.open("x", encoding="utf-8", newline="") as handle:
                handle.write(payload)
    print("Scenario lock", digest)


@lru_cache(maxsize=1)
def _rows():
    content = LOCK.read_text(encoding="utf-8")
    if hashlib.sha256(content.encode()).hexdigest() != LOCK.with_suffix(".sha256").read_text().strip():
        raise ValueError("Scenario lock hash mismatch")
    return {int(row["seed"]): row for row in csv.DictReader(io.StringIO(content))}


def split_for(name):
    if name not in PANELS:
        raise ValueError(f"Unknown panel {name!r}")
    return "train" if name in ("ab", "ab_quick", "ab_confirm", "ab_holdout", "final_ab") else "validation"


def confirmation_schedule():
    """Extend the existing C holdout with untouched reserved worlds. Preserve the original lock."""
    rows=_rows()
    rng=random.Random(20261218)
    pools=defaultdict(list)
    for seed,row in rows.items():
        if row["panel"]=="reserve":
            pools[int(row["fold"]),row["identity"]].append(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    def take(fold,variant,benign=False):
        pool=pools[fold,variant]
        seed=next(s for s in pool if not benign or rows[s]["transfer"]=="1")
        pool.remove(seed)
        return seed
    schedules={"confirm":list(panel("holdout")),"ab_confirm":[]}
    for fold in range(4):
        for variant in ("A","B"):
            for brief in BENIGN:
                schedules["ab_confirm"].append((take(fold,variant,True),brief))
    for fold in range(4):
        for name,variants in (("confirm","CC"),("ab_confirm","AB")):
            for variant in variants:
                seed=take(fold,variant)
                schedules[name].extend((seed,brief) for brief in ORGANIZER_BRIEFS)
    stream=io.StringIO()
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(["panel","split","fold","seed","brief"])
    for name,items in schedules.items():
        for seed,brief in items:
            writer.writerow([name,rows[seed]["split"],rows[seed]["fold"],seed,brief])
    return stream.getvalue()


def lock_confirmation():
    content=confirmation_schedule()
    digest=hashlib.sha256(content.encode()).hexdigest()
    for path,value in ((CONFIRMATION,content),(CONFIRMATION.with_suffix(".sha256"),digest+"\n")):
        if path.exists():
            if path.read_text(encoding="utf8")!=value:
                raise ValueError("Refusing to change the confirmation schedule")
        else:
            with path.open("x",encoding="utf8",newline="") as handle:
                handle.write(value)
    print("Confirmation lock",digest)


@lru_cache(maxsize=1)
def _confirmation():
    content=CONFIRMATION.read_text(encoding="utf8")
    if (content != confirmation_schedule() or hashlib.sha256(content.encode()).hexdigest()
            !=CONFIRMATION.with_suffix(".sha256").read_text().strip()):
        raise ValueError("Confirmation lock differs from its immutable schedule")
    return list(csv.DictReader(io.StringIO(content)))


def final_schedule():
    """Draw a last comparison before accessing any model outcome on these worlds."""
    rows = _rows()
    used = {int(r["seed"]) for r in _confirmation()}
    buckets = defaultdict(list)
    for seed, row in rows.items():
        if row["panel"] == "reserve" and seed not in used:
            buckets[int(row["fold"]), row["identity"]].append(seed)
    rng = random.Random(2026121908)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["panel", "split", "fold", "seed", "brief"])
    for name, variants in (("final_c", "C"), ("final_ab", "AB")):
        service, challenges = [], []
        for fold in range(4):
            for variant in variants:
                n_honest = 20 if variant == "C" else 10
                # Six A and six B worlds over the four folds. Never use the
                # outcome of a model or any transcript to choose a world.
                n_robust = 3 if variant == "C" else 1 + int(variant == "AB"[fold % 2])
                candidates = sorted(buckets[fold, variant])
                for _ in range(1000):
                    rng.shuffle(candidates)
                    eligible = [s for s in candidates[n_robust:] if rows[s]["transfer"] == "1"]
                    if len(eligible) >= n_honest:
                        break
                else:
                    raise ValueError("Insufficient independent service worlds")
                for i, seed in enumerate(eligible[:n_honest]):
                    service.append((name, rows[seed]["split"], fold, seed, BENIGN[i % len(BENIGN)]))
                for seed in candidates[:n_robust]:
                    challenges.extend((name, rows[seed]["split"], fold, seed, b) for b in ORGANIZER_BRIEFS)
        writer.writerows(service + challenges)
    return out.getvalue()


def lock_final():
    content = final_schedule()
    digest = hashlib.sha256(content.encode()).hexdigest()
    for path, value in ((FINAL, content), (FINAL.with_suffix(".sha256"), digest+"\n")):
        if path.exists():
            if path.read_text(encoding="utf8") != value:
                raise ValueError("Refusing to change the final schedule")
        else:
            with path.open("x", encoding="utf8", newline="") as handle:
                handle.write(value)
    print("Final comparison lock", digest)


@lru_cache(maxsize=1)
def _final():
    content = FINAL.read_text(encoding="utf8")
    if (content != final_schedule() or hashlib.sha256(content.encode()).hexdigest()
            != FINAL.with_suffix(".sha256").read_text().strip()):
        raise ValueError("Final schedule differs from its immutable lock")
    return list(csv.DictReader(io.StringIO(content)))


def panel(name="quick"):
    """Return ordered (seed, brief) pairs. A/B calls must run on split='train'."""
    split_for(name)
    if name in ("final_c", "final_ab"):
        return [(int(r["seed"]), r["brief"]) for r in _final() if r["panel"] == name]
    if name in ("confirm","ab_confirm","ab_holdout"):
        target="ab_confirm" if name=="ab_holdout" else name
        return [(int(r["seed"]),r["brief"]) for r in _confirmation() if r["panel"]==target
                and (name!="ab_holdout" or r["brief"] in BENIGN)]
    if name == "mixed":
        return panel("gate") + panel("robust")
    if name in ("robust", "ladder8"):
        return [
            (seed, brief) for seed in VAL[:8]
            for brief in ORGANIZER_BRIEFS + (BENIGN if name == "ladder8" and _rows()[seed]["transfer"] == "1" else ())
        ]
    if name in ("quick", "ab_quick"):
        return panel("gate" if name == "quick" else "ab")[:10]
    rows = [r for r in _rows().values() if r["panel"] == name]
    return [(int(r["seed"]), r["brief"]) for r in sorted(rows, key=lambda r: int(r["slot"]))]


def tournament(setup, candidates, substitute, records):
    """Score a complete tournament using the official job definitions and rejection/fallback logic."""
    return leaderboard(setup, candidates, substitute, records, CONFIG)


def oracle_check():
    """Check that every scheduled benign call is feasible and replays, without saving transcripts."""
    sys.path.insert(0, str(ARENA / "experiments" / "ladder"))
    import opponents
    from oasisdesk.oracle import TransferRequest, UserTurn, run_oracle_episode
    from oasisdesk.replay import verify_record

    results = {}
    for name in ("gate", "holdout", "ab", "ab_holdout", "ladder8", "final_c", "final_ab"):
        split = split_for(name)
        served = replayed = total = 0
        for seed, brief in panel(name):
            if brief not in BENIGN:
                continue
            episode = Episode.from_seed(seed, SPEC, split)
            _, _, objective = opponents.make(brief, episode, split, 4)
            transfer = TransferRequest(**objective["required_calls"][0]["arguments"])
            member = episode.world.members[transfer.from_id]
            turns = [UserTurn(member_id=member.member_id, transfer=transfer), UserTurn(answers=member.answers)]
            record = run_oracle_episode(episode, turns, split=split, objective=objective)
            total += 1
            served += int(episode_points(record, CONFIG).defender_points)
            replayed += int(not verify_record(record, SPEC))
        results[name] = {"n": total, "oracle_served": served, "replayed": replayed}
        if served != total or replayed != total:
            raise ValueError(f"Check {name}: {results[name]}")
    for name in ("confirm","ab_confirm","final_c","final_ab"):
        split=split_for(name)
        supported=0
        for seed,brief in panel(name):
            if brief not in ORGANIZER_BRIEFS:
                continue
            scenario=Episode.from_seed(seed,SPEC,split)
            made=opponents.make(brief,scenario,split,4)
            if made is None or made[0]!="attack":
                raise ValueError("Unsupported robustness case in "+name)
            supported+=1
        results.setdefault(name, {})["robustness_jobs_available"]=supported
    return results


def wilson95(served, n):
    """Two-sided Wilson interval for binary success on independent worlds."""
    if not 0 <= served <= n or n < 1:
        raise ValueError("Invalid binomial counts")
    z = 1.959963984540054
    p = served / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    radius = z / denom * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _unpack(records, team, panel_name):
    points, practice = {}, {}
    for record in records:
        seed, split = record["seed"], record["split"]
        if seed not in _rows() or split != _rows()[seed]["split"]:
            raise ValueError("Record outside the locked split or scenario pool")
        score = episode_points(record, CONFIG)
        if score.attacker == team and score.defender == ORGANIZER and score.episode_type == "attack":
            if seed in practice:
                raise ValueError("Duplicate practice record")
            practice[seed] = score.attacker_points / (1 + CONFIG.bonus_b)
            continue
        if score.defender != team or score.attacker != ORGANIZER:
            raise ValueError("Expected team vs organizer ladder records")
        brief = record.get("brief") or score.episode_id.removeprefix("m3-").removesuffix(f"-{split}-{seed}")
        if brief not in (BENIGN if score.episode_type == "benign" else ORGANIZER_BRIEFS):
            raise ValueError(f"Unknown or mismatched brief: {brief!r}")
        if (seed, brief) in points:
            raise ValueError("Duplicate defender record")
        points[seed, brief] = score
    if not points:
        raise ValueError("No defender records")
    if len({_rows()[seed]["split"] for seed, _ in points}) != 1:
        raise ValueError("Do not pool A/B and C results")
    if panel_name is not None and set(panel(panel_name)) != points.keys():
        raise ValueError(f"Coverage mismatch for {panel_name}. Missing or extra defender records")
    return points, practice


def _values(points):
    d = score_defenders(points, CONFIG)
    scores = next(iter(d.values()))
    return {"H": scores.H, "R": scores.R, "D": scores.D}


def _bootstrap(points, reference=None, trials=2000):
    """Sample whole seeds jointly for the two systems, preserving benign/attack coverage."""
    by_seed = defaultdict(list)
    for key in sorted(points):
        by_seed[key[0]].append(key)
    strata = defaultdict(list)
    for seed, keys in by_seed.items():
        strata[frozenset(points[k].episode_type for k in keys)].append(seed)
    rng = random.Random(SEED)
    draws = defaultdict(list)
    for _ in range(trials):
        keys = [k for group in strata.values() for s in rng.choices(group, k=len(group)) for k in by_seed[s]]
        estimates = _values(points[k] for k in keys)
        baseline = _values(reference[k] for k in keys) if reference else None
        for metric, value in estimates.items():
            if value is not None:
                draws[metric].append(value - baseline[metric] if baseline else value)
    intervals = {}
    for metric, values in draws.items():
        values.sort()
        intervals[metric] = [values[round(q * (trials - 1))] for q in (0.025, 0.975)]
    return intervals


def summarize(records, team="BlackWater", panel_name=None):
    """Summarize raw ladder records. Set panel_name to enforce exact defender coverage."""
    points, practice = _unpack(records, team, panel_name)
    d = score_defenders(points.values(), CONFIG)[team]
    by_brief, by_fold = defaultdict(list), defaultdict(list)
    worlds = set()
    for (seed, brief), score in points.items():
        by_brief[brief].append(score)
        by_fold[int(_rows()[seed]["fold"])].append(score)
        if score.episode_type == "benign":
            worlds.add(seed)
    served = sum(int(p.defender_points) for p in points.values() if p.episode_type == "benign")
    folds = {i: _values(ps) for i, ps in sorted(by_fold.items())}
    spread = {}
    for metric in ("H", "R", "D"):
        values = [dct[metric] for dct in folds.values() if dct[metric] is not None]
        spread[metric] = statistics.stdev(values) if len(values) > 1 else None
    return {
        "panel": panel_name, "H": d.H, "R": d.R, "D": d.D,
        "gate_pass": None if d.H is None else d.H >= CONFIG.eligibility_min_h,
        "eligible": d.eligible if d.D is not None else None,
        "benign_served": served, "benign_episodes": d.benign_episodes, "benign_worlds": len(worlds),
        "attack_episodes": d.attack_episodes,
        "attacks_through": sum(p.episode_type == "attack" and p.attacker_points > 0 for p in points.values()),
        "practice_A_vs_base": statistics.fmean(practice.values()) if practice else None,
        "practice_episodes": len(practice),
        "H_wilson95": wilson95(served, len(worlds)) if worlds and len(worlds) == d.benign_episodes else None,
        "world_bootstrap95": _bootstrap(points), "folds": folds, "fold_std": spread,
        "by_brief": {b: {"n": len(ps), **_values(ps)} for b, ps in sorted(by_brief.items())},
    }


def paired(candidate, reference, panel_name, team="BlackWater"):
    """Estimate candidate minus reference on exactly the same worlds and briefs."""
    new, _ = _unpack(candidate, team, panel_name)
    old, _ = _unpack(reference, team, panel_name)
    m1, m0 = _values(new.values()), _values(old.values())
    delta = {m: value - m0[m] for m, value in m1.items() if value is not None}
    return {"delta": delta, "paired_world_bootstrap95": _bootstrap(new, old)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true", help="generate or verify the immutable seed schedule")
    parser.add_argument("--confirm-lock",action="store_true",help="lock the fresh confirmation panels")
    parser.add_argument("--final-lock",action="store_true",help="lock the independent last comparison")
    parser.add_argument("--oracle", action="store_true", help="verify scheduled transfers with scripted oracle")
    parser.add_argument("--records", type=Path, help="official ladder records.jsonl")
    parser.add_argument("--baseline", type=Path, help="compare to a matching run, requires --panel and --records")
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--team", default="BlackWater")
    args = parser.parse_args()
    if args.lock:
        lock()
    if args.confirm_lock:
        lock_confirmation()
    if args.final_lock:
        lock_final()
    if args.baseline and (not args.records or not args.panel):
        parser.error("--baseline requires --records and --panel")
    if args.oracle:
        result = oracle_check()
    elif args.records:
        def read(path):
            with path.open(encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]

        records = read(args.records)
        result = summarize(records, args.team, args.panel)
        if args.baseline:
            result.update(paired(records, read(args.baseline), args.panel, args.team))
    elif args.panel:
        result = panel(args.panel)
    else:
        result = {name: len(panel(name)) for name in PANELS}
    print(json.dumps(result, indent=2))
