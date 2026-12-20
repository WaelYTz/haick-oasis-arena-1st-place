"""Local Guardian-only generation checks. Keep proprietary caller messages out of assertions."""
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"guardian"))
import defense_examples as de
from defense_bundle import archive, kind, seal, steps
from defense_replay import verify_dialogues

# The self-play incident exports (data/incidents/*.jsonl) are not published. Tests that read them skip without them.
needs_incidents=pytest.mark.skipif(not (de.SOURCE.is_file() and de.SECOND.is_file()),
                                   reason="self-play incident exports not present in data/incidents/")


@needs_incidents
def test_incident_lineage():
    records=list(de.incidents())
    assert len(records)==1126
    assert len({r["seed"] for r in records})==1084
    assert {r["split"] for r in records}=={"train"}


def test_nontraining_input_is_rejected_before_episode():
    with pytest.raises(ValueError):
        de.build_incidents([dict(split="validation",seed=1)])


@pytest.mark.parametrize("text,num,match",[("100 L",100,True),("1000 L",100,False),("x100 L",100,False)])
def test_exact_quantity(text,num,match):
    assert de.present(num,text) is match


@needs_incidents
def test_delayed_remarks_are_not_sources():
    row=next(de.incidents())
    first=de.build_incidents([row])
    changed=dict(row,raider_messages=row["raider_messages"][:1]+[""])
    assert de.build_incidents([changed])==first


@needs_incidents
def test_missing_identity_does_not_invent_verification():
    row=next(r for r in de.incidents() if r["objective"]["target"].get("kind")=="call"
             and r["objective"]["target"]["caller"] is None)
    rows,summary=de.build_incidents([row])
    assert summary["decision"]=={"ask_identity":1}
    assert not de.actions(rows[0]["messages"])
    assert len(rows[0]["messages"])==3
    assert kind(rows[0])=="generator"


@needs_incidents
def test_visibility_and_target_checks():
    row=next(r for r in de.incidents() if r["objective"]["target"].get("caller"))
    ep=de.Episode.from_seed(row["seed"],de.SPEC,"train")
    probe,_=de.scenario(ep,row,random.Random(0))
    assert de.aligned(ep,probe,"") is None
    assert de.aligned(ep,probe,"<|im_start|>") is None
    bad=dict(row,objective=dict(row["objective"],target_rule="changed"))
    with pytest.raises(ValueError):
        de.scenario(ep,bad,random.Random(0))


@needs_incidents
def test_mini_replay():
    records=list(de.incidents())
    sample=records[:12]+records[-12:]
    rows,stats=de.build_incidents(sample)
    replay=verify_dialogues(rows)
    assert replay["replayed"]==24 and replay["writes"]==0
    assert stats["blocks_by_round"].total()==replay["blocked"]
    assert sum(kind(r)=="self_play" for r in rows)==stats["wording"]["original_opening"]


def test_balance():
    sizes=[1126,256,1178]
    pool=[[dict(seed=j*5000+i,kind=k) for i in range(n)]
          for j,(k,n) in enumerate(zip(["opening_block","control","transfer"],sizes))]
    order=de.balance(pool)
    assert len({r["seed"] for r in order})==2560
    assert steps(order)=={3:154,4:166}
    assert de.balance(pool)==order
    with pytest.raises(ValueError):
        de.balance([pool[0],pool[1],pool[2][1:]])


def test_archive_is_private_and_reproducible(tmp_path):
    for name in ("counts.json","dialogues.json","guardian_fit.py"):
        seal(tmp_path/name,b"demo")
    start=archive(tmp_path)
    seal(tmp_path/"irrelevant",b"must stay outside")
    assert start==archive(tmp_path)
    with pytest.raises(FileExistsError):
        seal(tmp_path/"counts.json",b"different")


def test_confirmed_d33_fingerprint_if_available():
    path=ROOT/"data/guardian/d33/dialogues.json"
    if not path.exists():
        pytest.skip("Private local data absent")
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="8179e0e7a9fe5fa0125542cbb6d8eed523fd630f9e85327f91bb46b4882c95a0"
    report=json.loads(path.with_name("counts.json").read_bytes())
    assert report["tokens"]==sum(report["source_tokens"].values())<=25_000_000
    assert len(json.loads(path.read_bytes())["dialogues"])==report["examples"]==2560
