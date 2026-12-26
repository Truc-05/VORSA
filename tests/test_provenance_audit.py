import pytest

from experiments.e33_provenance_audit import attach_references, majority, round0_dependence, uniform_tie_accuracy


def test_plurality_tie_uses_only_votes_in_the_round():
    assert majority(["A", "B", "C"]) == "A"
    assert majority([None, "B", "B", "C"]) == "B"
    assert uniform_tie_accuracy(["A", "B", "C"], {"B"}) == pytest.approx(1 / 3)


def test_dependence_reference_respects_ensemble_boundaries():
    examples = []
    for cell, labels in [
        ("three|gsm8k", {"a": False, "b": False, "c": False}),
        ("three|gsm8k", {"a": True, "b": True, "c": True}),
        ("two|gsm8k", {"a": False, "b": True}),
    ]:
        examples.append({
            "cell": cell, "agents": list(labels), "labels": [labels],
            "buckets": [{agent: "answer" for agent in labels}],
        })
    report = round0_dependence(examples)["gsm8k"]
    assert report["complete"] == 3
    assert report["all_wrong"] == pytest.approx(1 / 3)
    assert report["null"] == pytest.approx((0.5 ** 3) * 2 / 3)


def test_truthfulqa_references_rejoin_only_matching_records():
    log = {"question_id": "id", "question": "Question", "ground_truth": "Primary"}
    refs = {"id": {**log, "correct_answers": ["Primary", "Alternate"]}}
    assert attach_references(log, "truthfulqa", refs)["correct_answers"] == ["Primary", "Alternate"]
    with pytest.raises(ValueError, match="Reference mismatch"):
        attach_references({**log, "ground_truth": "Different"}, "truthfulqa", refs)

    

def test_free_mad_score_replays_switch_and_averages_ties():
    from experiments.e35_reviewer_audit import free_mad_expected_accuracy

    early = {"agent_1": "A", "agent_2": "B"}
    tied = {"agent_1": "A", "agent_2": "B"}
    later = {"agent_1": "B", "agent_2": "B"}
    assert free_mad_expected_accuracy([early, tied], {"A"}) == 0.5
    assert free_mad_expected_accuracy([early, later], {"B"}) == 1.0
    assert free_mad_expected_accuracy([{"agent_1": None}, {"agent_1": None}], set()) == 0.0
