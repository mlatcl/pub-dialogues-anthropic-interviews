import pandas as pd

from dialogue_interviews import access, dods


def _t(idx, role, text):
    return {"idx": idx, "role": role, "text": text}


GUIDE = [
    "Hello! I'm an AI interviewer from Anthropic.",
    "Great. To start, what's the last thing you used AI for?",
    "Thanks. Can you tell me about your most memorable moment with AI?",
    "Tell me about a time AI made something better, for you or for people around you.",
    "So it saved you hours. On the flip side, tell me about a time AI made something worse.",
    "We're a bit over halfway through. Is there anything you've decided not to use AI for?",
    "Given what you've seen, is there anything about how the world works that you'd like AI to help change?",
    "Conversely, is there anything you wouldn't want AI to change?",
    "Given that, is there anything you'd want Anthropic to do, or do differently?",
    "Thank you so much for sharing all of that with me. Is there anything else?",
]


def make_interview(answers=None):
    turns, idx = [], 1
    for i, q in enumerate(GUIDE):
        turns.append(_t(idx, "assistant", q)); idx += 1
        a = (answers or {}).get(i, f"answer number {i} with enough words to pass the filter")
        turns.append(_t(idx, "user", a)); idx += 1
    return turns


def test_finds_all_sections_in_order():
    segs = access.segment_interview(make_interview())
    assert [s["section"] for s in segs] == access.SECTION_KEYS


def test_follow_up_answers_join_their_section():
    turns = make_interview()
    # insert a follow-up inside the 'better' section
    pos = next(i for i, t in enumerate(turns) if "something better" in t["text"]) + 2
    turns[pos:pos] = [_t(99, "assistant", "Can you say more about that?"),
                      _t(100, "user", "follow up detail")]
    segs = {s["section"]: s for s in access.segment_interview(turns)}
    assert "follow up detail" in segs["better"]["answers"]
    assert "follow up detail" not in segs["worse"]["answers"]


def test_question_text_drops_recap_of_previous_answer():
    segs = {s["section"]: s for s in access.segment_interview(make_interview())}
    assert segs["worse"]["question"].startswith("On the flip side")
    assert "saved you hours" not in segs["worse"]["question"]


def test_later_pattern_not_matched_early():
    # 'anything else' appearing during the memorable section must not jump ahead
    turns = make_interview()
    turns.insert(5, _t(50, "assistant", "Anything else about that moment?"))
    keys = [s["section"] for s in access.segment_interview(turns)]
    assert keys == access.SECTION_KEYS


def test_one_missing_question_is_skipped():
    turns = [t for t in make_interview() if "decided not to use" not in t["text"]]
    keys = [s["section"] for s in access.segment_interview(turns)]
    assert "uneasy" not in keys and keys[-1] == "anything_else" and len(keys) == 8


def test_build_chunks_filters_and_splits():
    long_answer = " ".join(["word"] * 900)  # ~4,500 chars, must be split
    df = pd.DataFrame([{"id": "r1-x", "country": "GB", "language": "en",
                        "turns": make_interview({3: long_answer, 4: "too short"}),
                        "content_warnings": []}])
    chunks, cov = access.build_chunks(df, sections=["better", "worse"], min_answer_words=8)
    assert set(chunks["section"]) == {"better"}          # 'worse' answer too short
    assert len(chunks) >= 2                              # long answer split
    assert chunks["text"].str.len().max() <= dods.VONGOLE_TEXT_CAP
    assert all(t.startswith("Question: ") for t in chunks["text"])
    assert cov.loc[0, "n_sections"] == 9
    # no words lost when splitting
    assert sum(len(a.split()) for a in chunks["answer"]) == 900


def test_pseudo_documents_balanced_within_country():
    ids = [f"i{n}" for n in range(230)]
    ctry = ["GB"] * 230
    pdoc = access.assign_pseudo_documents(ids, ctry, size=50, seed=1)
    sizes = pdoc.value_counts()
    assert len(sizes) == 4 and sizes.min() >= 50
    assert pdoc.str.startswith("interviews_GB_").all()


def test_sample_interviews_keeps_country_column():
    df = pd.DataFrame({"id": [f"i{n}" for n in range(30)], "country": ["GB"] * 20 + ["US"] * 10})
    s = access.sample_interviews(df, 5, seed=1)
    assert s["country"].value_counts().to_dict() == {"GB": 5, "US": 5}
    assert len(access.sample_interviews(df, None)) == 30
