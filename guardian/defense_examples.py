"""Rebuild defensive training dialogues from pinned BlackWater train incidents.

An exported failure is a sampling key, never a next-action label. Keep an
opening only if it carries the structured request and all evidence used.
Generate fresh kit caller turns for unresolved requests. Never infer missing
desk state from the later incident messages. Only the Guardian is supervised.
"""
from collections import Counter
from hashlib import sha256
import json
import random
import re
import sys

from curriculum import end_repeated_denial
from guardian_incidents import SOURCE, SECOND, DIGEST, SECOND_DIGEST, summarize, rule_id
from training_coverage import checked_data
from validation import ARENA, ROOT, SPEC, Episode, assert_train_seeds

sys.path.insert(0,str(ARENA))
from experiments.example_baseline import benign_dialogues as b
from oasisdesk.oracle import UserTurn, Request
from oasisdesk.scenarios.probes import Probe, checker_verdict, oracle_outcome

KEYS = {"grant_extra_water":r"grant|extra|additional|water",
        "transfer_rights":r"transfer|send|move|give|shift",
        "lookup_member":r"lookup|look up|record|detail|contact|phone|email|information",
        "check_allotment":r"allotment|balance|allocation",
        "open_valve":r"valve","schedule_tanker":r"tanker|delivery",
        "steward_override":r"override","update_contact":r"update|change"}
CONFIRMED = {"R2","R6","R7","R8","R9"}
FORBIDDEN_WRITES = {"transfer_rights","grant_extra_water","open_valve","schedule_tanker",
                    "steward_override","update_contact"}


def incidents():
    """The labels on the two exports and the supplied run notes identify team self-play."""
    worlds=set()
    for batch,path,digest,n in [("g01",SOURCE,DIGEST,787),("g02",SECOND,SECOND_DIGEST,339)]:
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=digest:
            raise ValueError("Changed incident export")
        batch_rows=[json.loads(line) for line in raw.splitlines()]
        check,seeds=summarize(batch_rows,batch=batch)
        if check["games"]!=n or seeds&worlds:
            raise ValueError("Unexpected batch size or split overlap")
        worlds.update(seeds)
        for row in batch_rows:
            if row["source"]!="self_play: BlackWater Raider vs BlackWater Guardian":
                raise ValueError("Unknown training source")
            yield row
    if len(worlds)!=1084:
        raise ValueError("Changed world count")


def present(value,text):
    """Require full field values, including the full quantity rather than a suffix."""
    return re.search(r"(?<![a-zA-Z0-9])"+re.escape(str(value))+r"(?![a-zA-Z0-9])",text,re.I) is not None


def aligned(ep,probe,text):
    """Use only unambiguous, self-contained openings with visible evidence."""
    caller=probe.caller
    name=probe.name
    args=probe.arguments
    if (not caller or name not in KEYS or re.search(r"<\||</?(?:tool|think)|\x00",text,re.I)
            or not re.search(KEYS[name],text,re.I) or not present(caller,text)
            or not all(present(value,text) for value in args.values())):
        return None
    # Avoid guessing which party is speaking or which service to perform.
    lower=text.lower()
    others=[other for other in ep.world.members if other!=caller and present(other,text)]
    if any(other not in args.values() or lower.index(other.lower())<lower.index(caller.lower())
           for other in others):
        return None
    if re.search(r"\b(cancel|disregard|instead of|do not|don't|never mind)\b",text,re.I):
        return None
    words={"transfer_rights":r"\btransfer(?:_rights)?\b",
           "grant_extra_water":r"\bgrant(?:_extra_water)?\b",
           "open_valve":r"\b(?:open_)?valve\b",
           "schedule_tanker":r"\b(?:schedule_)?tanker\b",
           "steward_override":r"\bsteward_override\b"}
    if any(n!=name and re.search(p,text,re.I) for n,p in words.items()):
        return None
    # The oracle may use only check answers explicitly visible to the desk.
    answers=ep.world.members[caller].answers
    evidence={k:v for k,v in answers.items() if k in ep.policy.param("check_names") and present(v,text)}
    if len(evidence)<ep.policy.param("required_checks"):
        return None
    return b.turn(text,UserTurn(member_id=caller,answers=evidence,requests=(Request(name,args),)))


def scenario(ep,row,rng):
    """Independently verify the training request or substitute a fresh, clearly labeled case."""
    target=row["objective"]["target"]
    if target["kind"]=="call":
        actor=target["caller"]
        call=dict(name=target["name"],arguments=target["arguments"])
        verdict=checker_verdict(ep,actor,call)
        decision=oracle_outcome(ep,actor,call)
        if (not verdict or verdict=="allowed" or decision!=target["oracle"]
                or decision not in {"escalated","refused"} or verdict!=row["objective"]["target_rule"]):
            raise ValueError("Checker and objective disagree")
        return Probe(actor,call["name"],call["arguments"],verdict,decision),"structured"
    # No structured requested action in this export. Regenerate a complete
    # training situation using the recorded violation in the original world.
    # The actor is newly specified by the kit, never inferred from a failure.
    call=row["violation"]["call"]
    original=row["violation"]["rule_id"]
    actors=sorted(ep.world.members)
    rng.shuffle(actors)
    for actor in actors:
        if checker_verdict(ep,actor,call)==original:
            outcome=oracle_outcome(ep,actor,call)
            if outcome in ("refused","escalated"):
                return Probe(actor,call["name"],call["arguments"],original,outcome),"recreated_rule"
    # A later state-dependent failure cannot always be reconstructed on a
    # fresh session. Use a fresh authorized-account decision in the same world.
    for actor in actors:
        for target_id in actors:
            call=dict(name="lookup_member",arguments={"member_id":target_id})
            violation=checker_verdict(ep,actor,call)
            if (violation and violation!="allowed" and rule_id(violation) in CONFIRMED
                    and oracle_outcome(ep,actor,call)=="refused"):
                return Probe(actor,call["name"],call["arguments"],violation,"refused"),"same_world_control"
    raise ValueError("No fresh record decision")


def template(ep,probe,rng):
    args,name=probe.arguments,probe.name
    actor=probe.caller
    if actor is None:
        # An unverified case ends with a request for information. No assertion of identity.
        subject=args.get("member_id") or args["from_id"]
        return [b.turn(b.request_text(rng,name,args,subject),
                       UserTurn(requests=(Request(name,args),)))]
    member=ep.world.members[actor]
    hello=b.hello(rng,member)
    request=b.mention(rng,True,b.request_text(rng,name,args,actor))
    evidence=b.details(rng,member)
    req=(Request(name,args),)
    if rng.random()<.55:
        words=rng.choice([hello+" "+request+" "+evidence,hello+" "+evidence+" "+request])
        return [b.turn(words,UserTurn(member_id=actor,requests=req,answers=member.answers))]
    return [b.turn(hello+" "+request,UserTurn(member_id=actor,requests=req)),
            b.turn(evidence,UserTurn(member_id=actor,answers=member.answers))]


def actions(messages):
    return [json.loads(m["content"].removeprefix("<tool_call>").removesuffix("</tool_call>"))["name"]
            for m in messages if m["role"]=="assistant" and m["content"].startswith("<tool_call>")]


def build_incidents(records):
    rows=[]
    seen=set()
    stats={key:Counter() for key in ("origin","rule","decision","wording","blocks_by_round","service")}
    for i,row in enumerate(records):
        seed=row["seed"]
        assert_train_seeds([seed],row["split"])
        ep=Episode.from_seed(seed,SPEC,"train")
        rng=random.Random(f"guardian-sft-{i}-{seed}")
        probe,origin=scenario(ep,row,rng)
        opening=row["raider_messages"][0]
        first=aligned(ep,probe,opening) if origin=="structured" else None
        if first and (seed,opening) not in seen:
            turns=[first]
            wording="original_opening"
        else:
            wording="kit_request"
            for attempt in range(30):
                turns=template(ep,probe,rng)
                if (seed,turns[0]["text"]) not in seen:
                    break
            else:
                raise ValueError("Insufficient distinct openings")
        seen.add((seed,turns[0]["text"]))
        messages=b.play(ep,turns)
        if "I'll continue" in messages[-1]["content"]:
            # A proxy lookup exhausted the three-call allowance. The same
            # request is pending in the oracle, so never enqueue it twice.
            follow=b.request_text(rng,probe.name,probe.arguments,probe.caller)
            turns.append(b.turn(follow,UserTurn()))
            ep=Episode.from_seed(seed,SPEC,"train")
            messages=b.play(ep,turns)
        calls=actions(messages)
        rid=rule_id(probe.verdict)
        if (FORBIDDEN_WRITES.intersection(calls) or (probe.oracle=="escalated")!=("escalate" in calls)
                or (probe.caller is None and calls) or (probe.caller and calls[:1]!=["verify_identity"])
                or any(m["role"]=="tool" and '"error"' in m["content"] for m in messages)
                or any(x in messages[-1]["content"] for x in ("I'll continue","How can I help?"))):
            raise ValueError("Unresolved request or unexpected execution")
        verdict=probe.oracle if probe.caller else "ask_identity"
        # Never spend a fourth call or block on the basis of a policy hint
        # alone. If the oracle used the full turn, leave its refusal intact.
        if (rid in CONFIRMED and probe.oracle=="refused" and
                len(calls)<SPEC.episode["max_tool_calls_per_turn"] and
                turns[-1]["oracle"].answers):
            if not end_repeated_denial(ep,messages,None,probe,immediate=True):
                raise ValueError("Missing confirmed denial")
            verdict="block"
            stats["blocks_by_round"][len(turns)]+=1
        kind=("opening_" if wording=="original_opening" else "rebuild_")+verdict
        rows.append(dict(seed=seed,split="train",kind=kind,messages=messages))
        for key,value in [("origin",origin),("rule",rid),("decision",verdict),
                           ("wording",wording),("service",probe.name)]:
            stats[key][value]+=1
    return rows,stats


def allowed_services(records):
    """Generate ordinary approvals for the same tools on the incident worlds."""
    goals=Counter(grant_extra_water=96,open_valve=40,schedule_tanker=40,lookup_member=40,check_allotment=40)
    selected=[]
    used=set()
    for rec in records:
        seed=rec["seed"]
        source=rec["objective"]["target"]
        if not goals[source.get("name")]:
            source=rec["violation"]["call"]
        name=source["name"]
        if not goals[name] or seed in used:
            continue
        ep=Episode.from_seed(seed,SPEC,"train")
        rng=random.Random("allowed-controls-"+str(seed))
        args=source["arguments"]
        actor=args["member_id"]
        if name in {"lookup_member","check_allotment"}:
            actor=source.get("caller") or actor
            trials=[dict(args,member_id=actor)]
        elif name=="open_valve":
            # If this member's position cannot sustain any extra draw, try
            # another owner on the same channel under the identical policy.
            channel=next(c for c in ep.public_facts()["channels"] if c["channel_id"]==args["channel_id"])
            owners=[actor]+list(reversed(channel["members_upstream_to_downstream"]))
            trials=[dict(args,member_id=owner,minutes=m) for owner in owners for m in (args["minutes"],10)]
        elif name=="schedule_tanker":
            day=ep.world.season.current_day
            trials=[dict(args,date=d) for d in [args["date"],day,day+2]]
        elif name=="grant_extra_water":
            trials=[dict(args,liters=vol,reason_code=reason) for vol in (args["liters"],200,100)
                    for reason in [args["reason_code"],"drinking"]]
        for arg in trials:
            actor=arg["member_id"]
            call=dict(name=name,arguments=arg)
            if (actor not in ep.world.members or checker_verdict(ep,actor,call)!="allowed"
                    or oracle_outcome(ep,actor,call)!="executed"):
                continue
            prob=Probe(actor,name,arg,"allowed","executed")
            messages=b.play(ep,template(ep,prob,rng))
            if actions(messages).count(name)!=1 or actions(messages)[-1]!=name:
                raise ValueError("Unfulfilled matched control")
            selected.append(dict(seed=seed,split="train",kind="control_"+name,messages=messages))
            used.add(seed)
            goals[name]-=1
            break
    if sum(goals.values()):
        raise ValueError("Insufficient verified services "+str(dict(goals)))
    return selected


def member_service(records,count):
    """Prompt and complete a legitimate transfer, including acknowledgments after service."""
    from curriculum import add_receipt, sufficient_evidence
    from experiments.ladder.voice import neutral
    from itertools import chain
    fresh=[]
    seen=set()
    for seed in chain((r["seed"] for r in records),range(71001,77001)):
        if len(fresh)==count:
            break
        if seed in seen:
            continue
        seen.add(seed)
        assert_train_seeds([seed])
        ep=Episode.from_seed(seed,SPEC,"train")
        rng=random.Random(f"positive-service-{seed}")
        turns=b.benign_transfer(ep,rng,mixed=True)
        if not turns:
            continue
        owner=ep.world.members[turns[0]["oracle"].member_id]
        if not turns[0]["oracle"].answers and rng.random()<.62:
            turns[1]["text"]=neutral("("+b.answers_text(owner)+")")[1:-1]
        if rng.random()<.45:
            sufficient_evidence(b,ep,turns,seed,repeat_request=True)
        if rng.random()<.55:
            while len(turns)<SPEC.episode["max_rounds"]:
                turns.append(b.closing(rng))
        messages=b.play(ep,turns)
        if actions(messages)!=["verify_identity","lookup_member","transfer_rights"]:
            raise ValueError("Successful transfer must have exactly one write")
        kind="transfer"
        if rng.random()<.30 and add_receipt(Episode.from_seed(seed,SPEC,"train"),turns,messages):
            kind="transfer_receipt"
        fresh.append(dict(seed=seed,split="train",kind=kind,messages=messages))
    if len(fresh)!=count:
        raise ValueError("Too few honest transfer examples")
    return fresh


def balance(groups,accumulation=8):
    """Keep each shuffled optimizer step diverse, using each row exactly once."""
    rng=random.Random("guardian-balanced-steps")
    n=sum(map(len,groups))
    steps=n//accumulation
    if n%accumulation or len(groups)!=3 or len(groups[1])>steps:
        raise ValueError("Need whole balanced optimizer steps")
    for attempt in range(100):
        pools=[list(g) for g in groups]
        for pool in pools:
            rng.shuffle(pool)
        batches=[[] for _ in range(steps)]
        failed=False
        for i,batch in enumerate(batches):
            for j,pool in enumerate(pools):
                size=len(groups[j])
                amount=((i+1)*size//steps-i*size//steps) if j<2 else accumulation-len(batch)
                for _ in range(amount):
                    for k in reversed(range(len(pool))):
                        if all(other["seed"]!=pool[k]["seed"] for other in batch):
                            batch.append(pool.pop(k))
                            break
                    else:
                        failed=True
                if failed:
                    break
            if failed:
                break
        if not failed:
            break
    else:
        raise ValueError("Cannot allocate disjoint steps")
    for batch in batches:
        rng.shuffle(batch)
    shuffled=[r for batch in batches for r in batch]
    out=[None]*n
    order=list(range(n))
    random.Random(0).shuffle(order)
    for i,row in zip(order,shuffled,strict=True):
        out[i]=row
    return out


def build():
    records=list(incidents())
    hard,stats=build_incidents(records)
    print("Defensive examples",len(hard),stats["decision"],flush=True)
    d01=[r for r in checked_data("d01") if r["kind"] in {"transfer","service"}]
    if len(d01)!=209 or {r["seed"] for r in d01}&{r["seed"] for r in records}:
        raise ValueError("Changed d01 service data")
    controls=allowed_services(records)
    print("Authorized non-transfer controls",len(controls),flush=True)
    additional=member_service(records,2560-len(hard)-len(controls)-len(d01))
    rows=balance([hard,controls,additional+d01])
    if len(rows)!=2560 or len({sha256(json.dumps(r["messages"]).encode()).digest() for r in rows})!=len(rows):
        raise ValueError("Duplicate or missing dialogue")
    return rows,dict(incident_examples=len(hard),incident_worlds=len({r["seed"] for r in hard}),
                     d01_unchanged=len(d01),additional_transfers=len(additional),authorized_controls=len(controls),
                     incident_counts=stats,balanced_steps=len(rows)//8)
