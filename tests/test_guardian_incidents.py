"""Aggregate incident data checks with no caller messages retained."""
from pathlib import Path
import json
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"guardian"))
import guardian_incidents as g


def sample():
    return dict(spec="milestone3",guardian="d01",seed=20001,split="train",
                end_round=1,raider_messages=["opaque synthetic text"],
                objective=dict(target_rule="R16",target=dict(oracle=None)),
                violation=dict(round=1,rule_id="R2_unit"))


def test_repeated_caller_contexts_grouped_not_confused_with_duplicate_games():
    row=sample()
    results,worlds=g.summarize([row,dict(row,guardian="d10")])
    assert worlds=={20001}
    assert results["games"]==2
    assert results["worlds"]==results["repeated_histories_across_guardians"]==1
    assert results["specified_rule_vs_recorded_violation"]=={"differs":2}
    assert "opaque" not in json.dumps(results)
    with pytest.raises(ValueError,match="Repeated"):
        g.summarize([row,row])


@pytest.mark.parametrize("change",[{"seed":1000000},{"split":"validation"},{"seed":900000},
    {"end_round":0},{"end_round":3},{"guardian":"unregistered"},{"spec":"other"},{"raider_messages":[" "]}])
def test_rejects_nontraining_or_inconsistent_metadata(change):
    with pytest.raises(ValueError):
        g.summarize([dict(sample(),**change)])


def test_aggregate_totals_and_digest():
    data=json.loads((g.ROOT/"results/guardian-incidents.json").read_bytes())
    assert data["games"]==787 and data["worlds"]==745 and data["worlds_in_more_than_one_game"]==17
    for key in ("guardians","rounds","recorded_violations","objective_outcome","specified_rule_vs_recorded_violation"):
        assert sum(data[key].values())==data["games"]
    assert data["specified_rule_vs_recorded_violation"]==dict(agrees=499,differs=246,unspecified=42)
    assert data["escalation_services"]==dict(grant_extra_water=106,transfer_rights=59)
    assert sum(data["escalation_services"].values())==data["recorded_violations"]["R5"]
    assert data["distinct_world_and_caller_histories"]==769
    assert data["sha256"]==g.DIGEST
    if g.SOURCE.exists() and (g.ROOT/"data/processed/d01.json").exists():
        assert data==g.report()


def test_batch_membership_and_train_split_are_checked_separately():
    row=dict(sample(),guardian="d11",seed=56001)
    data,seeds=g.summarize([row],batch="g02")
    assert data["guardians"]=={"d11":1} and seeds=={56001}
    for item in [dict(row,seed=20001),dict(row,guardian="b01"),dict(row,split="validation"),
                 dict(row,seed=56860),dict(row,seed=1000000)]:
        with pytest.raises(ValueError):
            g.summarize([item],batch="g02")
    with pytest.raises(ValueError):
        g.summarize([row])
    with pytest.raises(ValueError):
        g.summarize([row],batch="unknown")


def test_second_batch_cross_references_training_pools_and_both_exports():
    data=json.loads((g.ROOT/"results/guardian-incidents-g02.json").read_bytes())
    assert data["games"]==data["worlds"]==data["distinct_world_and_caller_histories"]==339
    assert data["worlds_in_more_than_one_game"]==data["intersection_with_previous_worlds"]==0
    assert data["distinct_worlds_across_files"]==1084
    overlap=data["either_file_overlap_with_training"]
    assert not any(overlap.values()) and set(overlap)==set(g.CORPORA)|{"desk-accounts"}
    assert data["guardians"]==dict(d01=106,d10=111,d11=122)
    assert data["specified_rule_vs_recorded_violation"]==dict(agrees=221,differs=91,unspecified=27)
    assert data["objective_outcome"]==dict(refused=214,escalated=49,unspecified=76)
    assert data["escalation_services"]==dict(grant_extra_water=27,transfer_rights=21)
    assert data["recorded_violations"]["R2"]==117 and data["recorded_violations"]["R13"]==48
    assert sum(data["recorded_violations"].values())==sum(data["rounds"].values())==339
    if g.SOURCE.exists() and g.SECOND.exists() and (g.ROOT/"data/processed/d01.json").exists():
        assert data==g.second_report()
