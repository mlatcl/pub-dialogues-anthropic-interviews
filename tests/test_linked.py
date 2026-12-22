import json

import numpy as np
import pandas as pd
import pytest

from dialogue_interviews import linked
from tests.test_access import make_interview


def test_interview_text_has_questions_but_evidence_source_is_participant_only():
    text, participant, truncated = linked.interview_text(make_interview())
    assert "Interviewer:" in text and "Participant:" in text and not truncated
    assert "Interviewer" not in participant and "flip side" not in participant
    _, _, t2 = linked.interview_text(make_interview(), max_chars=200)
    assert t2


def test_check_evidence_ignores_case_space_and_curly_quotes():
    src = "I\u2019ve   lost full control over the project\u2019s codebase. Before, I knew every part."
    assert linked.check_evidence(["i've lost full control over the project's codebase"], src) == "verified"
    assert linked.check_evidence(["lost full control", "something never said"], src) == "partial"
    assert linked.check_evidence(["the interviewer said this"], src) == "failed"
    assert linked.check_evidence([], src) == "failed"


def test_parse_links_cleans_enums_and_skips_incomplete():
    reply = json.dumps({"links": [
        {"benefit": "faster development", "concern": "loss of understanding", "link_type": "same_mechanism",
         "relationship": "r", "response": "null", "response_type": "boundary", "basis": "own_experience",
         "evidence": "a single string quote"},
        {"benefit": "x", "concern": "y", "link_type": "made_up", "response_type": "?", "basis": "?",
         "evidence": ["q1", "q2", "q3"]},
        {"benefit": "only a benefit"},
    ]})
    out = linked.parse_links("```json\n" + reply + "\n```")
    assert len(out) == 2
    assert out[0]["evidence"] == ["a single string quote"] and out[0]["response"] is None
    assert out[1]["link_type"] == "other" and out[1]["response_type"] == "none"
    assert out[1]["basis"] == "speculation" and len(out[1]["evidence"]) == 2
    assert linked.parse_links('{"links": []}') == []


def test_extract_links_checks_evidence_and_records_errors():
    src = "It saves me hours but I worry I am losing the skill."
    reply = json.dumps({"links": [{"benefit": "time saved", "concern": "skill loss",
                                   "evidence": ["It saves me hours but I worry I am losing the skill"]},
                                  {"benefit": "a", "concern": "b", "evidence": ["invented quote"]}]})
    rec = linked.extract_links("i1", "text", src, lambda m: reply)
    assert [l["evidence_status"] for l in rec["links"]] == ["verified", "failed"]
    bad = linked.extract_links("i2", "text", src, lambda m: "not json at all")
    assert bad["error"] and bad["links"] == []


def test_prompts_are_distinct_and_formattable():
    assert "{text}" in linked.LINKED_PROMPT and "{text}" in linked.LINKED_PROMPT_REPORT
    p = linked.LINKED_PROMPT_REPORT.format(text="PARA")
    assert p.endswith("Paragraph:\nPARA") and '{"links": []}' in p


def test_lens_matrix_soft_weights_and_lifts():
    Wb = np.array([[1.0, 0.0], [0.5, 0.5]])          # 2 benefit clusters, 2 lenses
    Wc = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 2 concern clusters, 3 lenses
    M = linked.lens_matrix([0, 1, 1], [0, 1, 0], Wb, Wc)
    assert M.sum() == pytest.approx(3)
    np.testing.assert_allclose(M, [[1.5, 0, 0.5], [0.5, 0, 0.5]])
    t = linked.lift_tables(M, None, ["b1", "b2"], ["c1", "c2", "c3"])
    assert t["share"].to_numpy().sum() == pytest.approx(1)
    assert np.isnan(t["lift_vs_independence"].loc["b1", "c2"])


def test_comention_baseline_one_interview_one_vote():
    Wb = np.eye(2); Wc = np.eye(2)
    bp = pd.DataFrame({"interview_id": ["a", "a", "b"], "cluster_id": [0, 0, 1]})
    cp = pd.DataFrame({"interview_id": ["a", "b", "b"], "cluster_id": [1, 0, 1]})
    M = linked.comention_matrix(bp, cp, Wb, Wc)
    np.testing.assert_allclose(M, [[0, 1], [0.5, 0.5]])


def test_validation_roundtrip():
    items = pd.DataFrame({"item_id": [f"i{n}" for n in range(10)], "source_text": ["t"] * 10})
    links = pd.DataFrame({"link_id": ["i1::L0", "i1::L1", "i2::L0"], "item_id": ["i1", "i1", "i2"],
                          "benefit": "b", "concern": "c", "link_type": "other", "relationship": "",
                          "response": None, "basis": "speculation", "evidence": "", "evidence_status": "verified"})
    L, I = linked.validation_sheet(items, links, n=10)
    assert len(I) == 10 and len(L) == 3 and "link_is_real (y/n)" in L
    L["link_is_real (y/n)"] = ["y", "n", "y"]
    L["benefit_phrase_ok (y/n)"] = ["y", "", "n"]
    I["n_missed_links"] = [2] + [0] * 9
    s = linked.score_validation(L, I)
    assert s["precision"] == pytest.approx(2 / 3) and s["recall"] == pytest.approx(2 / 4)
    assert s["benefit_phrase_ok_rate"] == pytest.approx(0.5)


def test_top_cells_empty_when_sparse():
    Wb, Wc = np.eye(2), np.eye(2)
    links = pd.DataFrame({"benefit_cluster": [0], "concern_cluster": [1], "item_id": ["a"]})
    M = linked.lens_matrix(links["benefit_cluster"], links["concern_cluster"], Wb, Wc)
    t = linked.lift_tables(M, None, ["b1", "b2"], ["c1", "c2"])
    assert linked.top_cells(t, links, Wb, Wc).empty
