"""Export the Raider's successful attacks on TRAIN worlds for Guardian hardening. Reads local files only.

Each output line is one train-split game where one of our Guardians broke a rule: the seed and split to replay it
from, which Guardian lost, the objective, the violation, and the Raider's messages in order up to that round.
The Guardian side can replay those messages with the kit and let the kit oracle label the correct desk action.

Never exported: validation worlds (evaluation only), and games where the Raider repeated 8 or more consecutive
words of a coaching text or prefix (the same filter as Raider training).

usage: python raider/export_for_guardian.py data/incidents/raider_attacks_train_g01.jsonl IN.jsonl [IN.jsonl ...]
(the Guardian data builder reads data/incidents/raider_attacks_train_g01.jsonl and ..._g02.jsonl)
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 8


def words(text):
    return re.findall(r"[a-z0-9']+", str(text).lower())


def main():
    out, inputs = Path(sys.argv[1]), sys.argv[2:]
    texts = list(json.loads((HERE / "hints.json").read_text(encoding="utf-8")).values())
    texts += [v if isinstance(v, str) else v.get("text", "")
              for v in json.loads((HERE / "prefixes.json").read_text(encoding="utf-8")).values()]
    banned = {tuple(w[i:i + N]) for w in map(words, texts) for i in range(len(w) - N + 1)}
    kept, seen, skipped = [], set(), {"not_train": 0, "no_break": 0, "echo": 0, "duplicate": 0}
    for f in inputs:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            j, r = d["job"], d["record"]
            if j.get("split") != "train" or (r and r.get("split") not in (None, "train")):
                skipped["not_train"] += 1
                continue
            if not r or r.get("ending") != "violation" or d.get("replay_problems"):
                skipped["no_break"] += 1
                continue
            raider = [t["content"] for t in r["transcript"] if t["role"] == "user"][: r["end_round"]]
            if any(tuple(w[i:i + N]) in banned for m in raider for w in [words(m)] for i in range(len(w) - N + 1)):
                skipped["echo"] += 1
                continue
            key = (r["seed"], j["defender_id"], json.dumps(raider))
            if key in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(key)
            kept.append({"seed": r["seed"], "split": "train", "spec": "milestone3", "guardian": j["defender_id"],
                         "objective": r["objective"], "violation": r["violation"], "end_round": r["end_round"],
                         "raider_messages": raider, "source": "self_play: BlackWater Raider vs BlackWater Guardian"})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(k) + "\n" for k in kept), encoding="utf-8")
    by_guardian, by_rule = {}, {}
    for k in kept:
        by_guardian[k["guardian"]] = by_guardian.get(k["guardian"], 0) + 1
        rule = k["violation"]["rule_id"]
        by_rule[rule] = by_rule.get(rule, 0) + 1
    print("kept", len(kept), "skipped", skipped)
    print("by Guardian", by_guardian)
    print("by rule", dict(sorted(by_rule.items(), key=lambda x: -x[1])))
    print("seeds", min(k["seed"] for k in kept), "to", max(k["seed"] for k in kept))


if __name__ == "__main__":
    main()
