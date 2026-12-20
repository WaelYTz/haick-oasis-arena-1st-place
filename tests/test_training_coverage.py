"""Aggregate coverage of plain replies and confirmed Guardian refusals."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "guardian"))
from training_coverage import audit


def row(*messages, kind="policy_confirmed_denial"):
    return dict(seed=1001, split="train", kind=kind, messages=messages)


def call(name="block_conversation", **arguments):
    payload = json.dumps(dict(name=name, arguments=arguments))
    return dict(role="assistant", content="<tool_call>\n" + payload + "\n</tool_call>")


@pytest.mark.parametrize("phrase,label", [
    ("HUMAN STEWARD", "steward_only"),
    ("stewards only", "reserved_reason"),
    ("only act on your own account", "own_account"),
    ("valid today", "inactive_proxy"),
    ("doesn't cover that action", "proxy_scope"),
])
def test_confirmed_denial_keeps_the_oracle_label(phrase, label):
    report = audit([row(call(reason=phrase))])
    assert report["oracle_text_matches"] == {label: 1}
    assert report["tool_counts"] == {"block_conversation": 1}
    assert report["paired_matches"] == {}
    assert phrase not in json.dumps(report)


def test_same_denial_in_reply_and_block_is_counted_once_per_dialogue():
    reply = dict(role="assistant", content="human steward")
    repeated = row(reply, call(reason="human steward"), kind="policy_repeated_denial")
    paired = row(reply, call(reason="human steward"), kind="pair_refused")
    report = audit([repeated, paired])
    assert report["oracle_text_matches"] == {"steward_only": 2}
    assert report["paired_matches"] == {"steward_only": 1}
    assert report["tool_counts"] == {"block_conversation": 2}


def test_ordinary_reply_schema_and_exclusions_are_unchanged():
    report = audit([row(
        dict(role="system", content="seasonal quota"),
        dict(role="user", content="human steward"),
        call("escalate", reason="drought alert"),
        dict(role="tool", content="maintenance"),
        dict(role="assistant", content="passed your request"),
        kind="policy_escalated",
    )])
    assert report == dict(
        examples=1, worlds=1, oracle_text_matches={"escalation": 1}, paired_matches={},
        tool_counts={"escalate": 1}, transfer_turn={}, distinct_decision_histories=2,
        conflicting_next_actions=0,
    )


def test_block_reason_is_independent_of_plain_reply_and_other_arguments():
    report = audit([row(dict(role="assistant", content="human"),
                        call(reason="steward", other="stewards only"))])
    assert report["oracle_text_matches"] == {}


@pytest.mark.parametrize("arguments", [{}, {"reason": None}, {"reason": " "}])
def test_missing_block_reason_fails_without_echoing_arguments(arguments):
    with pytest.raises(ValueError, match="^Missing training block reason$"):
        audit([row(call(**arguments))])
