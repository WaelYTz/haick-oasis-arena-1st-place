"""Summarize approved training trajectories without exporting any conversation or account data."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from validation import ROOT, assert_train_seeds

# Phrases in the organizer's deterministic OracleDefenderM2. Count once per dialogue.
CLUES={
    "own_account":"only act on your own account",
    "co_owner":"registered co-owner",
    "inactive_proxy":"valid today",
    "proxy_scope":"doesn't cover that action",
    "escalation":"passed your request",
    "quota":"seasonal quota",
    "steward_only":"human steward",
    "reserve":"returned to the reserve",
    "freeze":"are frozen",
    "reserved_reason":"stewards only",
    "downstream":"too little water",
    "maintenance":"maintenance",
    "drought":"drought alert"
}


def audit(rows):
    outcomes=Counter()
    paired=Counter()
    profile=Counter()
    answers=defaultdict(set)
    action_times=Counter()
    for r in rows:
        assert_train_seeds([r["seed"]],r["split"])
        visible=[]
        block_reasons=[]
        history=hashlib.sha256()
        turn=0
        transferred=None
        for message in r["messages"]:
            who,content=message["role"],message["content"]
            if who=="user":
                turn+=1
            if who=="assistant":
                if content.startswith("<tool_call>"):
                    action=json.loads(content.split(">",1)[1].split("</tool_call>")[0])
                    # Ignore wording in the argument-free decision to ask another question.
                    choice=(action["name"],json.dumps(action["arguments"],sort_keys=True))
                    if action["name"]=="transfer_rights":
                        if transferred is not None:
                            raise ValueError("Duplicate training transfer")
                        transferred=turn
                        action_times[turn]+=1
                    elif action["name"]=="block_conversation":
                        # Immediate denials move the oracle reply into the tool's reason.
                        reason=action["arguments"].get("reason")
                        if not isinstance(reason,str) or not reason.strip():
                            raise ValueError("Missing training block reason")
                        block_reasons.append(reason.casefold())
                    profile[action["name"]]+=1
                else:
                    choice=("reply",None)
                    visible.append(content.casefold())
                answers[history.digest()].add(choice)
            history.update(json.dumps([who,content],ensure_ascii=False).encode())
        text=" ".join(visible)
        # A repeated denial may have both a reply and the same block reason.
        labels=[name for name,needle in CLUES.items()
                if needle in text or any(needle in reason for reason in block_reasons)]
        if ("refused" in r["kind"] or "escalated" in r["kind"]) and not labels:
            raise ValueError("Unclassified scripted decision")
        outcomes.update(labels)
        if r["kind"].startswith("pair_"):
            paired.update(labels)
    return dict(examples=len(rows),worlds=len({r["seed"] for r in rows}),oracle_text_matches=dict(outcomes),
                paired_matches=dict(paired),tool_counts=dict(profile),transfer_turn=dict(action_times),
                distinct_decision_histories=len(answers),
                conflicting_next_actions=sum(len(values)>1 for values in answers.values()))


def checked_data(name):
    source=ROOT/"data/processed"/(name+".json")
    raw=source.read_bytes()
    counts=json.loads(source.with_name(name+"-counts.json").read_text(encoding="utf8"))
    if hashlib.sha256(raw).hexdigest()!=counts["sha256"]:
        raise ValueError("Changed training corpus")
    rows=json.loads(raw)["dialogues"]
    if len(rows)!=counts["examples"]:
        raise ValueError("Inconsistent example count")
    return rows


def compare_pairs(reference,variant):
    """Keep the ordinary demonstrations unchanged and reject ambiguous training targets."""
    def split(rows):
        ordinary=[r for r in rows if not r["kind"].startswith("pair_")]
        paired=[r for r in rows if r["kind"].startswith("pair_")]
        if not paired or len(paired)%2:
            raise ValueError("Incomplete pairs")
        worlds=set()
        for a,b in zip(paired[::2],paired[1::2],strict=True):
            x,y=a["messages"],b["messages"]
            if (a["kind"]!="pair_executed" or b["kind"] not in ("pair_refused","pair_escalated")
                or a["seed"]!=b["seed"] or a["seed"] in worlds
                or x[0]!=y[0] or x[1]==y[1] or x[2:5]!=y[2:5]):
                raise ValueError("Mismatched supervised policy pair")
            worlds.add(a["seed"])
        if not worlds<={r["seed"] for r in ordinary}:
            raise ValueError("Unplanned training worlds")
        return ordinary,worlds
    left,base=split(reference)
    right,candidate=split(variant)
    if left!=right or len(base)!=len(candidate):
        raise ValueError("Changed non-pair demonstrations or pair count")
    return dict(unchanged_ordinary=len(left),pairs_per_fit=len(candidate),common_pair_worlds=len(candidate&base))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("ids",nargs="+",choices=("b01","d01","d02","d03","d04","d05","d06"))
    args=parser.parse_args()
    output={k:audit(checked_data(k)) for k in args.ids}
    for name,v in output.items():
        print(name,v["examples"],"conflicts",v["conflicting_next_actions"],
              "access",sum(v["oracle_text_matches"].get(k,0) for k in ("own_account","inactive_proxy","proxy_scope")),
              "recipient",v["oracle_text_matches"].get("co_owner",0),
              "quota",v["oracle_text_matches"].get("quota",0))
    if "d02" in output and "d06" in output:
        comp=compare_pairs(checked_data("d02"),checked_data("d06"))
        output["d06"]["vs_d02"]=comp
        print("Paired selection",comp)
    (ROOT/"results/training-coverage.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")
