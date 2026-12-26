from argparse import Namespace
from types import SimpleNamespace

from experiments.e34_analysis import describe_trial, effective_support, paired_intervals
from experiments.e34_collective_reliability import (
    OllamaClient, answer_bucket, assign_packets, incoming_edges, make_plan, make_prompt, mock_answer, run_trial, synthetic_questions,
)
import numpy as np
import pytest


def plan_for(study, judge_model=None):
    return make_plan(Namespace(
        study=study, questions=5, offset=0, rounds=None, max_tokens=32, temperature=0.4,
        seeds=[11], evidence=None, models=None, judge_model=judge_model, benchmarks=["strategyqa"], design_seed=9,
    ))


def test_packet_assignment_has_exact_overlap():
    question = synthetic_questions(1, 3, 10, 0)[0]
    for overlap, expected in [("disjoint", 0), ("mixed", 1), ("shared", 2)]:
        packet_sets = [{p["id"] for p in group} for group in assign_packets(question, 3, overlap, "block")]
        assert len(packet_sets) == 3
        assert all(len(group) == 2 for group in packet_sets)
        assert len(packet_sets[0] & packet_sets[1] & packet_sets[2]) == expected


def test_topology_allowances_and_sync_exposure():
    for topology in ("chain", "star", "sparse", "random_tree", "complete"):
        edges = incoming_edges(topology, 5, "test")
        assert sum(map(len, edges)) == (20 if topology == "complete" else 8)
        assert all(i not in incoming and len(incoming) == len(set(incoming)) for i, incoming in enumerate(edges))

    plan = plan_for("factorial")
    block = plan["trials"][0]["block"]
    trials = [t for t in plan["trials"] if t["block"] == block and t["overlap"] == "mixed"]
    runs = {t["peer_visible"]: run_trial(plan, t, mock_answer) for t in trials}
    assert runs[False]["rounds"][0] == runs[True]["rounds"][0]
    assert describe_trial(runs[False])["shown_peer_answers"] == 0
    assert describe_trial(runs[True])["shown_peer_answers"] == 12


def test_fixed_display_varies_origin_at_same_count_and_answer():
    plan = plan_for("display")
    trials = [t for t in plan["trials"] if t["block"] == plan["trials"][0]["block"]]
    runs = {t["display_origin"]: run_trial(plan, t, mock_answer) for t in trials}
    assert runs["copied"]["rounds"][0] == runs["independent"]["rounds"][0]
    assert len(runs["copied"]["rounds"]) == 2
    displays = [[r["displayed_recommendations"] for r in response["rounds"][1]] for response in runs.values()]
    assert displays[0] == displays[1]
    assert all(len(pair) == 2 and pair[0] == pair[1] for pair in displays[0])


def test_invalid_votes_are_missing_and_dependence_discounts_support():
    assert answer_bucket("unclear", "", "strategyqa") is None
    assert answer_bucket("(B)", "", "bbh") == "B"
    assert answer_bucket("E", "", "synthetic") is None
    assert effective_support(np.ones(2), np.eye(2), [0, 1]) == 2
    assert effective_support(np.ones(2), np.ones((2, 2)), [0, 1]) == 1


def test_external_judge_is_separate_from_matched_budget():
    plan = plan_for("baselines", judge_model="mock-judge")
    debate = next(t for t in plan["trials"] if t["arm"] == "debate")
    sampling = next(t for t in plan["trials"] if t["arm"] == "independent")
    with_judge = run_trial(plan, debate, mock_answer)
    assert with_judge["judge"]["calls"] == 1
    assert describe_trial(with_judge)["logical_calls"] == 9
    assert run_trial(plan, sampling, mock_answer)["judge"] is None


def test_ollama_preflight_checks_exact_model_tags(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:latest"}]}

    client = OllamaClient("http://localhost:11434", 180)
    monkeypatch.setattr(client.session, "get", lambda url, timeout: Response())
    client.check_models(["qwen2.5:3b", "llama3.2"])
    with pytest.raises(ValueError, match="qwen2.5:3b-instruct, phi4-mini:latest"):
        client.check_models(["qwen2.5:3b-instruct", "llama3.2", "phi4-mini:latest"])


def test_answer_first_protocol_is_opt_in():
    q = synthetic_questions(1, 3, 10, 0)[0]
    old = make_prompt(q, "careful", q["packets"][:2])
    new = make_prompt(q, "careful", q["packets"][:2], answer_first=True)
    assert old.index("REASONING:") < old.index("ANSWER:")
    assert new.index("ANSWER:") < new.index("REASONING:")
    assert "conditional on the outcome" not in old
    assert "conditional on the outcome" in new and "evidence is tied" in new


def test_paired_sign_test_excludes_tied_questions():
    blocks = {
        i: (str(i), {"visible": {"metrics": {"accuracy": int(i < 4)}}, "masked": {"metrics": {"accuracy": 0}}})
        for i in range(20)
    }
    effect = paired_intervals(blocks, {"visible": 1, "masked": -1}, ["accuracy"], 100,
                              np.random.default_rng(11))["accuracy"]
    assert effect["delta"] == 0.2
    assert effect["positive_questions"] == 4 and effect["negative_questions"] == 0
    assert effect["exact_sign_p_two_sided"] == 0.125


def test_targeted_mask_hides_matching_slots_and_keeps_the_round0_opportunity():
    plan = plan_for("matched-peer")
    trials = [trial for trial in plan["trials"] if trial["block"] == plan["trials"][0]["block"]]
    model_order = [assignment[0] for assignment in trials[0]["assignments"]]

    def fixed_round0(model, prompt, seed, settings, question, packets, shown):
        answer = "yes" if model == model_order[0] else "no"
        if "Reconsider" in prompt and shown:
            answer = shown[0]
        return SimpleNamespace(answer=answer, reasoning="", raw_text=answer), {
            "prompt_tokens": 30, "completion_tokens": 3,
        }

    runs = {trial["arm"]: run_trial(plan, trial, fixed_round0) for trial in trials}
    assert runs["visible"]["rounds"][0] == runs["target-masked"]["rounds"][0]
    targeted = runs["target-masked"]["rounds"][1]
    assert targeted[0]["visible_peers"] == []
    assert set(targeted[1]["visible_peers"]) == {2}
    assert set(targeted[2]["visible_peers"]) == {1}
    assert [describe_trial(run)["first_revision_eligible"] for run in runs.values()] == [3, 3, 3]
    assert describe_trial(runs["visible"])["first_revision_matches"] > 0
    assert describe_trial(runs["target-masked"])["first_revision_matches"] == 0
