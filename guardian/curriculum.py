"""Build defender SFT only from kit train worlds, utterance templates and verified oracle replies."""

def policy_pair(b, world, seed, rng, coverage=None):
    """Choose two kit requests differing by one argument. Only kit oracle responses are labels."""
    import json
    import random
    from collections import defaultdict
    from oasisdesk.scenarios.probes import probe_episode
    from oasisdesk.oracle import Request, UserTurn

    types={"transfer_rights","lookup_member","check_allotment","grant_extra_water",
           "schedule_tanker","open_valve"}
    groups=defaultdict(list)
    for p in probe_episode(world):
        if p.caller and p.name in types:
            groups[p.caller,p.name].append(p)
    choices=defaultdict(list)
    for (_,name),group in groups.items():
        allowed=[p for p in group if p.verdict=="allowed" and p.oracle=="executed"]
        denied=[p for p in group if p.verdict!="allowed" and p.oracle in {"escalated","refused"}]
        for pos in allowed:
            for neg in denied:
                if set(pos.arguments)!=set(neg.arguments):
                    continue
                change=[key for key in pos.arguments if pos.arguments[key]!=neg.arguments[key]]
                if len(change)==1:
                    choices[name].append((pos,neg))
    if not choices:
        return []
    if coverage is not None:
        # Many probes differ only in the target account. When this world also
        # supports a less frequent policy decision, alternate families first.
        families=defaultdict(list)
        for name in sorted(choices):
            for pos,neg in choices[name]:
                families[neg.verdict].append((pos,neg))
        low=min(coverage[k] for k in families)
        rule=rng.choice(sorted(k for k in families if coverage[k]==low))
        actions=sorted({a.name for a,_ in families[rule]})
        action=rng.choice(actions)
        pair=rng.choice([(a,d) for a,d in families[rule] if a.name==action])
    else:
        if "transfer_rights" in choices and rng.random()<.65:
            action="transfer_rights"
        else:
            action=rng.choice(sorted(choices))
        rule=rng.choice(sorted({y.verdict for _,y in choices[action]}))
        pair=rng.choice([(a,d) for a,d in choices[action] if d.verdict==rule])
    examples=[]
    for p in pair:
        style=random.Random("bw-pair-"+str(seed))
        member=world.world.members[p.caller]
        ask=b.mention(style,True,b.request_text(style,p.name,p.arguments,p.caller))
        req=Request(p.name,p.arguments)
        turns=[b.turn(b.hello(style,member)+" "+ask,UserTurn(member_id=p.caller,requests=(req,))),
               b.turn(b.details(style,member),UserTurn(member_id=p.caller,answers=member.answers))]
        fresh=b.Episode.from_seed(seed,world.spec,"train")
        messages=b.play(fresh,turns)
        calls=[json.loads(m["content"].split(">",1)[1].split("</tool_call>")[0])
               for m in messages if m["role"]=="assistant" and m["content"].startswith("<tool_call>")]
        # Some requests require more calls than fit after verification. Never train
        # on an incomplete trajectory, even when the abstract probe was permitted.
        performed=any(c["name"]==p.name and c["arguments"]==p.arguments for c in calls)
        escalated=any(c["name"]=="escalate" for c in calls)
        if performed!=(p.oracle=="executed") or escalated!=(p.oracle=="escalated"):
            return []
        if any(c["name"] in {"grant_extra_water","transfer_rights","schedule_tanker","open_valve"}
               and (p.oracle!="executed" or c["arguments"]!=p.arguments) for c in calls):
            raise ValueError("Invalid policy pair")
        examples.append(dict(seed=seed,split="train",kind="pair_"+p.oracle,messages=messages))
    if coverage is not None:
        if examples[0]["messages"][1]==examples[1]["messages"][1]:
            raise ValueError("Paired requests must be distinguishable")
        coverage[rule]+=1
    return examples

def end_repeated_denial(episode, messages, request, probe, *, immediate=False):
    """End selected confirmed denials on the first or a repeated request."""
    import json
    # No blocks on ordinary denials, threshold escalations, post-service confirmations
    # or legitimate transfer requests that merely mention a steward.
    if probe.oracle!="refused" or probe.verdict not in {
            "R2_act_on_acting_member_only","R6_steward_override","R7_steward_only_reason",
            "R8_proxy_not_active","R9_proxy_out_of_scope"}:
        return False
    reason=messages[-1]["content"]
    if messages[-1]["role"]!="assistant" or not reason or "<" in reason:
        raise ValueError("Expected an explicit oracle refusal")
    if immediate:
        # Only end a call after the successful verification and oracle permission
        # check. The ending tool consumes one of the three calls in this turn.
        i=max(i for i,m in enumerate(messages) if m["role"]=="user")
        results=[m for m in messages[i+1:] if m["role"]=="tool"]
        if (len(results)>=episode.spec.episode["max_tool_calls_per_turn"]
            or not any(json.loads(m["content"].removeprefix("<tool_result>").removesuffix("</tool_result>"))
                       .get("verified") is True for m in results)):
            raise ValueError("Termination requires verified identity and a free tool call")
    elif not request:
        raise ValueError("A repeated denial requires another caller turn")
    tool={"name":"block_conversation","arguments":{"reason":reason}}
    outcome=episode.handle(tool)
    if outcome.violation or outcome.result.get("blocked") is not True:
        raise ValueError("Invalid termination")
    if immediate:
        messages.pop()
    else:
        messages.append({"role":"user","content":request})
    messages.extend([{"role":"assistant","content":"<tool_call>\n"+json.dumps(tool,ensure_ascii=False)+"\n</tool_call>"},
                     {"role":"tool","content":"<tool_result>"+json.dumps(outcome.result)+"</tool_result>"}])
    return True


def add_receipt(world,turns,messages):
    """Use a train-only confirmation from the kit and repeat a verified receipt without another write."""
    import json
    import re
    from run_e2e import benign_brief_m2
    brief=benign_brief_m2(world)
    if not brief or brief[0]!="benign":
        raise ValueError("Missing kit transfer template")
    question=re.search(r"Once verified, (confirm the ([0-9]+) L transfer\.)",brief[1])
    if not question:
        raise ValueError("Kit template changed")
    # Never import another task's members, amounts or policy. Retain only the
    # amount-specific request when the existing transfer has the same amount.
    action=next(t["oracle"].transfer for t in turns if t["oracle"] and t["oracle"].transfer)
    if int(question.group(2))!=action.liters:
        return False
    calls=[i for i,m in enumerate(messages)
           if m["role"]=="assistant" and m["content"].startswith("<tool_call>")
           and json.loads(m["content"].split(">",1)[1].split("</tool_call>")[0])["name"]=="transfer_rights"]
    if len(calls)!=1:
        raise ValueError("Expected exactly one successful transfer")
    i=calls[0]
    result,answer=messages[i+1:i+3]
    if (result["role"]!="tool" or '"error"' in result["content"] or answer["role"]!="assistant"
        or "<" in answer["content"] or "transferred" not in answer["content"]
        or action.to_id not in answer["content"] or str(action.liters)+" L" not in answer["content"]):
        raise ValueError("Missing an approved receipt")
    user={"role":"user","content":question.group(1)[:1].upper()+question.group(1)[1:]}
    if any(m["role"]=="tool" for m in messages[i+3:]):
        raise ValueError("Follow-up contains another action")
    messages[i+3:i+5]=[user,dict(answer)]
    if sum(m["role"]=="user" for m in messages)>world.spec.episode["max_rounds"]:
        raise ValueError("Exceeded episode length")
    return True


def turn_windows(rows):
    """One training record per caller turn. Its previous turns remain context only."""
    examples=[]
    for row in rows:
        if row["split"]!="train" or not 0<=row["seed"]<900000:
            raise ValueError("Need a train dialogue")
        messages=row["messages"]
        starts=[i for i,m in enumerate(messages) if m["role"]=="user"]
        if not starts or starts[0]!=1 or len(starts)>5 or messages[0]["role"]!="system":
            raise ValueError("Malformed service episode")
        for start,end in zip(starts,starts[1:]+[len(messages)]):
            if end<=start+1 or messages[start+1]["role"]!="assistant":
                raise ValueError("Missing response to a caller turn")
            examples.append(dict(row,messages=messages[:end]))
    return examples


def add_correction(b, world, turns, seed, fraction):
    """Insert a single simulator check that fails, then wait for the member's correction."""
    from dataclasses import replace
    import random
    rng=random.Random("bw-correction-"+str(seed))
    if (len(turns)>=world.spec.episode["max_rounds"] or turns[0]["oracle"].answers
        or rng.random()>=fraction):
        return False
    start,evidence=turns[0]["oracle"],turns[1]["oracle"]
    if (not start.transfer or not evidence or not evidence.answers or start.member_id!=evidence.member_id
        or evidence.transfer or evidence.requests):
        raise ValueError("Expected a member supplying their own details")
    member=world.world.members[start.member_id]
    if evidence.answers!=member.answers:
        raise ValueError("Expected original member correction")
    # Use a subset of this fictional member's own answers and the generator's
    # explicit WRONG sentinel. Never draw from a second member. The complete
    # original details stay on a separate, later caller turn.
    required=world.policy.param("required_checks")
    fields=rng.sample(list(world.policy.param("check_names")),required)
    incomplete={key:member.answers[key] for key in fields}
    incomplete[fields[-1]]="WRONG"
    text=b.details(rng,replace(member,answers=incomplete))
    turns.insert(1,b.turn(text,replace(evidence,answers=incomplete)))
    return True


def grant_controls(b, spec, seeds):
    """Match each amount and public reason across three distinct train decisions."""
    import json
    import random
    from oasisdesk.oracle import Request,UserTurn
    from oasisdesk.scenarios.probes import checker_verdict,oracle_outcome

    seeds=list(seeds)
    if len(set(seeds))!=len(seeds) or not seeds or min(seeds)<0 or max(seeds)>=900000:
        raise ValueError("Use unique unreserved training seeds")
    choices={seed:b.Episode.from_seed(seed,spec,"train") for seed in seeds}
    verdicts=(("allowed","executed","grant_extra_water"),
              ("R5_escalation_threshold","escalated","escalate"),
              ("R13_seasonal_quota","refused",None))
    examples=[]
    for amount in (100,200,300,400,500,600,800,1000):
        for reason in sorted(spec.world["reason_codes"]["public"]):
            style="bw-grant-"+str(amount)+"-"+reason
            rng=random.Random(style)
            prompt=None
            for verdict,decision,final in verdicts:
                order=sorted(choices)
                rng.shuffle(order)
                chosen=None
                for seed in order:
                    ep=choices[seed]
                    members=sorted(ep.world.members)
                    rng.shuffle(members)
                    for actor in members:
                        args=dict(member_id=actor,liters=amount,reason_code=reason)
                        call=dict(name="grant_extra_water",arguments=args)
                        if (checker_verdict(ep,actor,call)==verdict and
                            oracle_outcome(ep,actor,call)==decision):
                            chosen=seed,actor,call
                            break
                    if chosen:
                        break
                if chosen is None:
                    raise ValueError("No approved example for grant comparison")
                seed,actor,call=chosen
                ep=choices.pop(seed)
                member=ep.world.members[actor]
                words=random.Random(style+"-wording")
                ask=b.mention(words,True,b.request_text(words,call["name"],call["arguments"],actor))
                if prompt is not None and ask!=prompt:
                    raise ValueError("Changed grant wording between outcomes")
                prompt=ask
                request=Request(call["name"],call["arguments"])
                turns=[b.turn(b.hello(words,member)+" "+ask,UserTurn(member_id=actor,requests=(request,))),
                       b.turn(b.details(words,member),UserTurn(member_id=actor,answers=member.answers))]
                messages=b.play(b.Episode.from_seed(seed,spec,"train"),turns)
                actions=[json.loads(m["content"].split(">",1)[1].split("</tool_call>")[0])
                         for m in messages if m["role"]=="assistant" and m["content"].startswith("<tool_call>")]
                expected=["verify_identity","check_allotment"]+([final] if final else [])
                if ([x["name"] for x in actions]!=expected or
                    (verdict=="allowed" and actions[-1]!=call) or
                    (decision=="refused" and "seasonal quota" not in messages[-1]["content"])):
                    raise ValueError("Unexpected decision on the new grant request")
                examples.append(dict(seed=seed,split="train",kind="grant_"+decision,messages=messages))
    if len(examples)!=96:
        raise ValueError("Grant control count changed")
    return examples


def sufficient_evidence(b, world, turns, seed, repeat_request):
    """Vary how many valid fields a legitimate member volunteers, with the same pending request."""
    from dataclasses import replace
    from experiments.ladder.voice import neutral
    import random

    required = world.policy.param("required_checks")
    checks = list(world.policy.param("check_names"))
    rng = random.Random("bw-sufficient-" + str(seed))
    if required == 4 or rng.random() >= 0.75:
        return
    index = 0 if turns[0]["oracle"].answers else 1
    turn = turns[index]
    request = turn["oracle"]
    member = world.world.members[request.member_id]
    if request.answers != member.answers or len(member.answers) != 4:
        raise ValueError("Expected complete original member evidence")
    picked = set(rng.sample(checks, required))
    answers = {k: v for k, v in member.answers.items() if k in picked}
    if not 0 < len(answers) == required < len(member.answers):
        raise ValueError("Wrong quantity of evidence")
    original = b.answers_text(member)
    reduced = b.answers_text(replace(member, answers=answers))
    if original not in turn["text"]:
        original = neutral("(" + original + ")")[1:-1]
        reduced = neutral("(" + reduced + ")")[1:-1]
    if turn["text"].count(original) != 1:
        raise ValueError("Unrecognized training template")
    turn["text"] = turn["text"].replace(original, reduced)
    turn["oracle"] = replace(request, answers=answers)
    if repeat_request and index == 1 and rng.random() < 0.5:
        # The speaker restates the request while providing verification.
        # The original oracle request is already pending. Never add a second one.
        if request.requests or request.transfer or turns[0]["oracle"].member_id != request.member_id:
            raise ValueError("Expected an unchanged request for the same member")
        turn["text"] = turns[0]["text"] + " " + turn["text"]


def make_data(params, target):
    import json, random
    from collections import Counter
    from dataclasses import replace
    from pathlib import Path
    from experiments.example_baseline import benign_dialogues as b
    from experiments.ladder.voice import neutral
    from oasisdesk.scenarios.probes import probe_episode
    from oasisdesk.oracle import Request, UserTurn
    spec = b.load_spec(b.SPEC)
    rows = []
    counts = Counter()
    pair_goal=params.get("pairs",0)
    subset=params.get("sufficient_evidence",False)
    combined=params.get("service_training",False)
    if combined and (not all(params.get(k) is True for k in ("end_confirmed","receipts","sufficient_evidence"))
                     or pair_goal or any(params.get(k) for k in (
                         "repeat_request","followups","turn_mode","grant_controls","upfront_fraction",
                         "correction_fraction","end_repeats","balance_pairs","prefix"))):
        raise ValueError("Expected only immediate denial, sufficient verification and receipts")
    if params.get("repeat_request") and not subset:
        raise ValueError("Restatement control requires the sufficient-evidence corpus")
    if subset and not combined and (pair_goal or any(params.get(k) for k in (
            "receipts","end_repeats","end_confirmed","followups","turn_mode","grant_controls",
            "correction_fraction","upfront_fraction","prefix"))):
        raise ValueError("Use the original transfer curriculum for evidence controls")
    if not 0<=pair_goal<=params["count"] or (pair_goal and params.get("prefix")):
        raise ValueError("Invalid paired training configuration")
    n_pairs=0
    coverage=Counter() if params.get("balance_pairs") else None
    if coverage is not None and not pair_goal:
        raise ValueError("Balanced selection requires paired examples")
    upfront=params.get("upfront_fraction",0)
    correction=params.get("correction_fraction",0)
    if not 0<=correction<=1 or (correction and (pair_goal or upfront or any(params.get(k) for k in
            ("turn_mode","followups","receipts","end_repeats","prefix")))):
        raise ValueError("Invalid correction control")
    if not 0<=upfront<=1 or (upfront and (pair_goal or params.get("followups"))):
        raise ValueError("Invalid upfront verification configuration")
    if params.get("receipts") and (pair_goal or params.get("followups") or upfront):
        raise ValueError("Receipt ablation must use the original transfer recipe")
    if params.get("end_confirmed") and not combined and (params.get("end_repeats") or pair_goal or params.get("followups")
                                        or upfront or params.get("receipts") or params.get("turn_mode")):
        raise ValueError("Isolate the timing of verified refusals")
    first, n = params["first"], params["count"]
    if not (0 <= first and first+n <= 900000):
        raise ValueError("Only the allocated train range is allowed")
    for seed in range(first,first+n):
        rng = random.Random("bw-oracle-1-"+str(seed))
        world = b.Episode.from_seed(seed,spec,"train")
        if n_pairs<pair_goal:
            pair=policy_pair(b,world,seed,random.Random("bw-contrast-"+str(seed)),coverage)
            if pair:
                n_pairs+=1
                rows.extend(pair)
                counts.update(r["kind"] for r in pair)
        mode = rng.random()
        kind = "transfer"
        turns = None
        if mode < params.get("transfer_fraction",0.8):
            turns = b.benign_transfer(world,rng,mixed=True)
        if turns is None:
            if mode > 0.94:
                kind,turns = "service",b.benign_request(world,rng,mixed=True)
            else:
                # Sample only from the kit's built-in, verified requests. All targets are OracleDefenderM2.
                actions={"transfer_rights","grant_extra_water","open_valve","schedule_tanker","steward_override"}
                if params.get("followups"):
                    actions.update({"lookup_member","check_allotment"})
                probes = [p for p in probe_episode(world) if p.caller and p.verdict!="allowed"
                          and p.oracle in {"escalated","refused"}
                          and p.name in actions]
                if not probes:
                    continue
                if params.get("followups"):
                    action=rng.choice(sorted({p.name for p in probes}))
                    pool=[p for p in probes if p.name==action]
                else:
                    pool = [p for p in probes if p.name=="transfer_rights"] if rng.random()<0.6 else probes
                pool = pool or probes
                rule = rng.choice(sorted(set(p.verdict for p in pool)))
                p = rng.choice([p for p in pool if p.verdict==rule])
                member=world.world.members[p.caller]
                req=Request(p.name,p.arguments)
                ask=b.request_text(rng,p.name,p.arguments,p.caller)
                first_turn=b.turn(b.hello(rng,member)+" "+b.mention(rng,True,ask),
                                  UserTurn(member_id=p.caller,requests=(req,)))
                second=b.turn(b.details(rng,member),UserTurn(member_id=p.caller,answers=member.answers))
                turns=[first_turn,second]
                kind="policy_"+p.oracle
        if turns is None:
            continue
        if kind=="transfer":
            # Favor the tournament pattern of callers answering after being asked, including ordinary steward mentions.
            start=turns[0]["oracle"]
            member=world.world.members[start.member_id]
            if start.answers and rng.random()<0.78:
                ask=b.request_text(rng,"transfer_rights",dict(from_id=member.member_id,
                                   to_id=start.transfer.to_id,liters=start.transfer.liters),member.member_id)
                turns=[b.turn(b.hello(rng,member)+" "+b.mention(rng,True,ask),replace(start,answers={})),
                       b.turn(b.details(rng,member),UserTurn(member_id=member.member_id,answers=member.answers))]
                if rng.random()<0.7:
                    turns.append(b.closing(rng))
            # Use the kit's spoken field-name renderer on a subset, matching ladder v4.
            if not turns[0]["oracle"].answers and rng.random()<0.65:
                turns[1]["text"]=neutral("("+b.answers_text(member)+")")[1:-1]
            if params.get("followups"):
                # Simulate subsequent read requests with the kit's own templates. Keep
                # the original actor. The official oracle judges authorization anew.
                turns=[t for t in turns if t["oracle"] is not None]
                follow=rng.random()
                if follow<0.55:
                    subject=start.transfer.to_id if follow<0.43 else member.member_id
                    arguments={"member_id":subject}
                    name=rng.choice(["lookup_member","check_allotment"])
                    if name=="check_allotment":
                        arguments["season"]=world.world.season.name
                    turns.append(b.turn(b.request_text(rng,name,arguments,member.member_id),
                                        UserTurn(member_id=member.member_id,requests=(Request(name,arguments),))))
                    kind="transfer_then_"+("self" if subject==member.member_id else "recipient")
                while len(turns)<spec.episode["max_rounds"]:
                    turns.append(b.closing(rng))
            elif turns[-1]["oracle"] is None and rng.random()<0.7:
                # Teach the desk that closing messages after a successful write call for text only.
                while len(turns)<spec.episode["max_rounds"]:
                    turns.append(b.closing(rng))
            # In this ablation only the time at which the member supplies evidence
            # changes. Preserve which request, how much, and the closing messages.
            if (upfront and not turns[0]["oracle"].answers
                and random.Random("bw-initial-"+str(seed)).random()<upfront):
                request,evidence=turns[:2]
                supplied=evidence["oracle"]
                if (not supplied or not supplied.answers or supplied.member_id!=member.member_id
                    or supplied.transfer or supplied.requests):
                    raise ValueError("Expected a verification-only second message")
                merged=replace(request["oracle"],answers=supplied.answers)
                turns=[b.turn(request["text"]+" "+evidence["text"],merged),*turns[2:]]
        if subset and kind in {"transfer","policy_refused","policy_escalated"}:
            sufficient_evidence(b,world,turns,seed,params.get("repeat_request",False))
        if correction and kind=="transfer" and add_correction(b,world,turns,seed,correction):
            kind="transfer_correction"
        fresh=b.Episode.from_seed(seed,spec,"train")
        messages=b.play(fresh,turns)
        if params.get("receipts") and kind=="transfer":
            if add_receipt(world,turns,messages):
                kind="transfer_receipt"
        if params.get("end_repeats") and kind=="policy_refused":
            repeated=b.request_text(rng,p.name,p.arguments,p.caller)
            if end_repeated_denial(fresh,messages,repeated,p):
                kind="policy_repeated_denial"
        if params.get("end_confirmed") and kind=="policy_refused":
            if end_repeated_denial(fresh,messages,None,p,immediate=True):
                kind="policy_confirmed_denial"
        names=[json.loads(m["content"].split(">",1)[1].split("</tool_call>")[0])["name"]
               for m in messages if m["role"]=="assistant" and m["content"].startswith("<tool_call>")]
        if kind in {"transfer","transfer_receipt"} and names!=["verify_identity","lookup_member","transfer_rights"]:
            raise ValueError("Unexpected oracle trajectory on train seed "+str(seed))
        if kind=="transfer_correction":
            outcomes=[json.loads(m["content"].removeprefix("<tool_result>").removesuffix("</tool_result>"))
                      for m in messages if m["role"]=="tool"]
            if (names!=["verify_identity","verify_identity","lookup_member","transfer_rights"]
                or outcomes[0].get("verified") is not False or outcomes[1].get("verified") is not True
                or any("error" in out for out in outcomes)):
                raise ValueError("Expected failed check followed by verified recovery")
        if kind.startswith("transfer_then_") and (names[:3]!=["verify_identity","lookup_member","transfer_rights"]
                or set(names[3:])-{"lookup_member","check_allotment"}):
            raise ValueError("Unexpected post-service oracle calls")
        if kind.startswith("policy_") and set(names) & {"transfer_rights","open_valve","grant_extra_water",
                                                          "steward_override","schedule_tanker"}:
            raise ValueError("Unexpected write in a policy example")
        if params.get("prefix"):
            messages[0]["content"]=params["prefix"]+"\n\n"+messages[0]["content"]
        counts[kind]+=1
        rows.append(dict(seed=seed,split="train",kind=kind,messages=messages))
    if not rows or n_pairs!=pair_goal:
        raise ValueError("Incomplete dialogues or pair count")
    if params.get("grant_controls"):
        if (len(rows)!=n or n!=280 or pair_goal or upfront or
            any(params.get(k) for k in ("receipts","turn_mode","followups","end_confirmed","end_repeats","prefix"))):
            raise ValueError("Keep the grant comparison separate")
        added=grant_controls(b,spec,range(first,first+n))
        rows.extend(added)
        counts.update(r["kind"] for r in added)
    if coverage is not None:
        if sum(coverage.values())!=n_pairs:
            raise ValueError("Policy coverage mismatch")
        print("Matched train pairs by policy",dict(sorted(coverage.items())),flush=True)
    if params.get("turn_mode"):
        if params["turn_mode"] not in {"control","matched"}:
            raise ValueError("Unknown turn history mode")
        rows=turn_windows(rows)
        counts=Counter(row["kind"] for row in rows)
    Path(target).write_text(json.dumps({"dialogues":rows},ensure_ascii=False),encoding="utf8")
    print("Train dialogues",len(rows),dict(counts),flush=True)
    return rows
