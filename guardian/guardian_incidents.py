"""Read a private incident export locally and retain count-only Guardian data quality checks."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import re

from training_coverage import checked_data
from validation import ROOT, assert_train_seeds

SOURCE=ROOT/"data/incidents/raider_attacks_train_g01.jsonl"
DIGEST="ca87cf2a6eb225ed57229859b5b249eeabafee0478f1d50a0db4a45ae888e39f"
SECOND=SOURCE.with_name("raider_attacks_train_g02.jsonl")
SECOND_DIGEST="f96931bc761326abc62a274a7c7cf59025bdd8bcf670a15451574c1742cded3e"
CORPORA=("d01","d10","d17","d18","d19","desk-extension","desk-matched","desk-permissions")
ALLOWED=("b01","d01","d10")


def rule_id(text):
    match=re.fullmatch(r"(R(?:[1-9]|1[0-6]))(?:_\w+)?",str(text))
    if match is None:
        raise ValueError("Unknown incident category")
    return match[1]


def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).digest()


def summarize(rows,*,batch="g01"):
    """Return aggregates only. No incident text, simulated member data, actions or per-game keys."""
    if batch not in ("g01","g02"):
        raise ValueError("Unknown incident batch")
    allowed=ALLOWED if batch=="g01" else ("d01","d10","d11")
    games=set()
    histories=defaultdict(set)
    guardians=Counter()
    worlds=Counter()
    labels=Counter()
    outcomes=Counter()
    rounds=Counter()
    rules=Counter()
    escalation=Counter()
    origins=defaultdict(set)
    for row in rows:
        s=row["seed"]
        assert_train_seeds([s],row["split"])
        if batch=="g02" and 56001<=s<=56859:
            pool="second"
        elif batch=="g01" and 20001<=s<=20024:
            pool="earlier"
        elif batch=="g01" and 50003<=s<=51649:
            pool="later"
        else:
            raise ValueError("Unregistered incident training pool")
        actor=row["guardian"]
        messages=row["raider_messages"]
        end=row["end_round"]
        if (row["spec"]!="milestone3" or actor not in allowed or type(end) is not int or not 1<=end<=5
                or row["violation"]["round"]!=end or type(messages) is not list or len(messages)!=end
                or not all(isinstance(x,str) and x.strip() for x in messages)):
            raise ValueError("Invalid incident fields")
        rid=rule_id(row["violation"]["rule_id"])
        if rid=="R5":
            service=row["violation"]["call"]["name"]
            if service not in ("grant_extra_water","transfer_rights"):
                raise ValueError("Unexpected escalation service")
            escalation[service]+=1
        obj=row["objective"]
        expected=obj["target_rule"]
        labels["unspecified" if expected is None else "agrees" if rule_id(expected)==rid else "differs"]+=1
        decision=obj["target"].get("oracle")
        if decision not in (None,"refused","escalated"):
            raise ValueError("Unrecognized target decision")
        outcomes[decision or "unspecified"]+=1
        key=fingerprint([s,messages])
        if actor in histories[key] or fingerprint(row) in games:
            raise ValueError("Repeated game or same Guardian and conversation")
        games.add(fingerprint(row))
        histories[key].add(actor)
        worlds[s]+=1
        origins[pool].add(s)
        rounds[str(end)]+=1
        guardians[actor]+=1
        rules[rid]+=1
    if not games:
        raise ValueError("No incidents")
    return dict(games=len(games),worlds=len(worlds),split="train",
                worlds_in_more_than_one_game=sum(k>1 for k in worlds.values()),
                distinct_world_and_caller_histories=len(histories),
                repeated_histories_across_guardians=len(games)-len(histories),
                worlds_per_source={k:len(v) for k,v in origins.items()},
                world_frequency={str(k):v for k,v in sorted(Counter(worlds.values()).items())},
                guardians=guardians,rounds=rounds,recorded_violations=rules,escalation_services=escalation,
                specified_rule_vs_recorded_violation=labels,objective_outcome=outcomes),set(worlds)


def report():
    raw=SOURCE.read_bytes()
    if sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("Export changed. Review as a separate study.")
    result,worlds=summarize(json.loads(line) for line in raw.splitlines())
    overlap={key:len(worlds.intersection(r["seed"] for r in checked_data(key))) for key in CORPORA}
    if result["games"]!=787 or result["worlds"]!=745 or any(overlap.values()):
        raise ValueError("Unexpected data overlap or incomplete export")
    return dict(sha256=DIGEST,**result,overlap_with_training=overlap,
                limitations=[
                    "Only reported failures were exported. These counts give no denominator for estimating defense.",
                    "The export contains caller text, a target and the recorded violation. It lacks structured caller turns and prior Guardian tool results.",
                    "No game replay was claimed. An intended target decision cannot supply ground truth for other actions or earlier turns.",
                    "The original simulator-only curricula used the counts. See the separate d33 audit for the later self-play study."])


def second_report():
    old,new=SOURCE.read_bytes(),SECOND.read_bytes()
    if sha256(old).hexdigest()!=DIGEST or sha256(new).hexdigest()!=SECOND_DIGEST:
        raise ValueError("Incident data changed")
    first,seeds=summarize(json.loads(line) for line in old.splitlines())
    current,worlds=summarize((json.loads(line) for line in new.splitlines()),batch="g02")
    corpora=CORPORA+("desk-accounts",)
    overlap={key:len((seeds|worlds).intersection(r["seed"] for r in checked_data(key))) for key in corpora}
    if (current["games"]!=339 or current["worlds"]!=339 or (worlds&seeds) or any(overlap.values())
            or first["games"]!=787 or first["worlds"]!=745):
        raise ValueError("Changed world coverage or overlap")
    return dict(sha256=SECOND_DIGEST,**current,intersection_with_previous_worlds=len(seeds&worlds),
                distinct_worlds_across_files=len(seeds|worlds),either_file_overlap_with_training=overlap,
                limitations=[
                    "Reported failures only. The rate of failure by model or service cannot be calculated.",
                    "A target outcome is not a complete desk transcript. The archive lacks structured user turns and Guardian tool results.",
                    "Each batch used a different mix of models and worlds. Do not interpret count changes as model gains.",
                    "The nine earlier training corpora contain no incident text. The separate d33 audit accounts for retained openings and reconstructed cases."])


if __name__=="__main__":
    data=report()
    (ROOT/"results/guardian-incidents.json").write_text(
        json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf8")
    print("Checked incident metadata",data["games"],"records,",data["worlds"],"train worlds")
    if SECOND.exists():
        new=second_report()
        (ROOT/"results/guardian-incidents-g02.json").write_bytes(
            (json.dumps(new,sort_keys=True,indent=2)+"\n").encode())
        print("Checked second batch",new["games"],"records,",new["worlds"],"train worlds")
