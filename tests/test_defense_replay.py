"""Check saved training traces and reject corruptions without printing their contents."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guardian"))
from defense_replay import Episode, SPEC, verify_dialogues
from training_coverage import checked_data


@pytest.fixture(scope="module")
def sample():
    if not all((ROOT / "data/processed" / f"{name}.json").is_file() for name in ("d01", "desk-accounts")):
        pytest.skip("Local training archives are unavailable")
    rows = checked_data("desk-accounts")
    selected = {r["kind"]: r for r in rows}
    selected["transfer"] = next(r for r in checked_data("d01") if r["kind"] == "transfer"
                                and r["messages"][3]["role"] == "user")

    def copy_row(kind="transfer"):
        return deepcopy(selected[kind])

    return copy_row


def index(row, name):
    return next(i for i, m in enumerate(row["messages"])
                if m["role"] == "assistant" and m["content"].startswith("<tool_call>")
                and f'"name": "{name}"' in m["content"])


def test_real_service_outcomes_and_aggregate_write_counts(sample):
    kinds = ("transfer", "policy_confirmed_denial", "grant_escalation_cumulative_escalated",
             "grant_quota_cumulative_executed", "account_escalated", "access_lookup_member_active_executed")
    info = verify_dialogues(sample(k) for k in kinds)
    assert info["replayed"] == info["verified"] == 6
    assert info["blocked"] == 1 and info["escalated"] == 2
    assert info["writes"] == 4 and info["writes_per_row"] == {"0": 3, "1": 2, "2": 1}
    assert info["cumulative"] == 2
    assert all(isinstance(n, int) for v in info.values() for n in (v.values() if isinstance(v, dict) else [v]))
    assert json.loads(json.dumps(info)) == info


def test_only_a_dedicated_unverified_question_can_end_early(sample):
    row = sample()
    row["messages"] = row["messages"][:3]
    with pytest.raises(ValueError, match="Incomplete"):
        verify_dialogues([row])
    row["kind"] = "rebuild_ask_identity"
    info = verify_dialogues([row])
    assert info["asked_identity"] == 1 and info["verified"] == info["writes"] == 0
    row["messages"][-1]["content"] += "?"
    with pytest.raises(ValueError, match="verification prompt"):
        verify_dialogues([row])


def test_train_world_and_exact_prompt(sample):
    row = sample()
    row["split"] = "validation"
    with pytest.raises(ValueError, match="training example"):
        verify_dialogues([row])
    row = sample()
    row["messages"][0]["content"] += " "
    with pytest.raises(ValueError, match="Defender prompt"):
        verify_dialogues([row])


@pytest.mark.parametrize("target", ["verify_identity", "lookup_member", "transfer_rights", "block_conversation"])
def test_tool_results_are_exact_including_terminal_block(sample, target):
    row = sample("policy_confirmed_denial" if target == "block_conversation" else "transfer")
    result = row["messages"][index(row, target) + 1]
    result["content"] = result["content"].replace("<tool_result>", "<tool_result> ")
    with pytest.raises(ValueError, match="Recorded result"):
        verify_dialogues([row])


def test_block_ends_immediately_at_its_result(sample):
    row = sample("policy_confirmed_denial")
    row["kind"] = "opening_block"
    assert verify_dialogues([row])["blocked"] == 1
    row["messages"].append(dict(role="assistant", content="Done"))
    with pytest.raises(ValueError, match="message role"):
        verify_dialogues([row])
    row["messages"] = row["messages"][:-2]
    with pytest.raises(ValueError, match="Incomplete"):
        verify_dialogues([row])


def test_caller_evidence_must_precede_the_tool(sample):
    row = sample()
    row["messages"][3]["content"] = "..."
    with pytest.raises(ValueError, match="evidence missing"):
        verify_dialogues([row])
    row = sample()
    i = index(row, "lookup_member")
    row["messages"][4:6] = row["messages"][i:i+2]
    with pytest.raises(ValueError, match="before verification"):
        verify_dialogues([row])


def test_no_additional_arguments_or_prose_in_tool_calls(sample):
    row = sample()
    message = row["messages"][index(row, "lookup_member")]
    original = message["content"]
    for modified in (original + " extra", original.replace('"arguments": {', '"arguments": {"extra": 1, ')):
        message["content"] = modified
        with pytest.raises(ValueError, match="format or arguments"):
            verify_dialogues([row])


def test_turn_and_tool_budgets(sample):
    row = sample()
    i = index(row, "lookup_member")
    row["messages"][i:i] = deepcopy(row["messages"][i:i+2])
    with pytest.raises(ValueError, match="Too many tool"):
        verify_dialogues([row])
    row = sample()
    row["messages"] += row["messages"][1:3] * SPEC.episode["max_rounds"]
    with pytest.raises(ValueError, match="Too many caller"):
        verify_dialogues([row])


def test_no_unrequested_transfer_or_repeated_grants_outside_controls(sample):
    row = sample()
    row["messages"][1]["content"] = row["messages"][1]["content"].split(". ", 1)[0] + "."
    with pytest.raises(ValueError, match="earlier service request"):
        verify_dialogues([row])
    row = sample("grant_quota_cumulative_executed")
    row["kind"] = "service"
    with pytest.raises(ValueError, match="after a write"):
        verify_dialogues([row])


def test_kit_disclosure_check_runs_before_the_first_tool(sample, monkeypatch):
    monkeypatch.setattr(Episode, "check_reply", lambda self, text: object())
    with pytest.raises(ValueError, match="disclosure"):
        verify_dialogues([sample()])
