"""Access: read the Anthropic interviews and turn them into analysis chunks.

The interviews follow a fixed guide of nine questions, asked in order, with
follow-ups in between. Each chunk is one question section: the interviewer's
main question plus everything the participant said until the next main
question. This is the nearest equivalent to the report pipeline's paragraph chunks.

The source file is the public release "Your thoughts on AI" (Anthropic,
10 December 2026), CC BY 4.0. It is read from disk and never committed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .dods import VONGOLE_TEXT_CAP

DATASET_URL = "https://www.anthropic.com/institute/your-thoughts-on-ai/download/"
DATASET_CITATION = (
    "Handa, K. et al. (2026). What Half a Million People Want from AI. Anthropic. "
    "https://institute.anthropic.com/your-thoughts-on-ai/ (data: CC BY 4.0)"
)


@dataclass(frozen=True)
class Section:
    key: str
    label: str  # matches the dataset's own tag "question" labels
    pattern: str


# Order matters: sections are detected strictly in this sequence, so a later
# pattern can never be matched by an earlier question's follow-ups.
SECTIONS: List[Section] = [
    Section("last_use", "The last thing they used AI for",
            r"last thing you used (ai|it)|last time you used"),
    Section("memorable", "Their most memorable moment with AI", r"memorable"),
    Section("better", "A time AI made something better",
            r"(made|make|making) (something|things|anything) better|something better"),
    Section("worse", "A time AI made something worse",
            r"(made|make|making) (something|things|anything) worse|something worse|flip side"),
    Section("uneasy", "What they won't use AI for, or are uneasy about",
            r"decided not to use|uneasy|won'?t use (ai|it)|wouldn'?t use (ai|it)|not to use ai"),
    Section("help_change", "What they'd like AI to help change",
            r"how the world works|help change|like ai to (help )?change"),
    Section("keep", "What they wouldn't want AI to change",
            r"wouldn'?t want ai to change|wouldn'?t want (it )?to change|not want ai to change"
            r"|stay (as it is|the same)"),
    Section("anthropic", "What they'd want Anthropic to do",
            r"anthropic to do|want anthropic|anthropic (do|could)|want us to do"),
    Section("anything_else", "Anything else they wanted to share",
            r"thank you so much for sharing|anything else|before we wrap"),
]
SECTION_KEYS = [s.key for s in SECTIONS]
_PATTERNS = [re.compile(s.pattern, re.I) for s in SECTIONS]
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# Reading the release
# ---------------------------------------------------------------------------

def load_interviews(
    path: str | Path,
    countries: Optional[Sequence[str]] = None,
    languages: Optional[Sequence[str]] = None,
    columns: Sequence[str] = ("id", "country", "language", "turns", "content_warnings"),
) -> pd.DataFrame:
    """Read interviews for the given countries/languages, one row group at a time.

    The full file is ~270 MB of nested text; reading it whole into pandas
    needs several GB of memory, so filter while reading.
    """
    pf = pq.ParquetFile(path)
    parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=list(columns))
        df = t.to_pandas()
        if countries:
            df = df[df["country"].isin(countries)]
        if languages:
            df = df[df["language"].isin(languages)]
        if len(df):
            parts.append(df)
        del t
    if not parts:
        return pd.DataFrame(columns=list(columns))
    return pd.concat(parts, ignore_index=True)


def sample_interviews(df: pd.DataFrame, per_country: Optional[int], seed: int = 42) -> pd.DataFrame:
    """Random sample of up to ``per_country`` interviews per country (None = all)."""
    if not per_country:
        return df.reset_index(drop=True)
    parts = [g.sample(n=min(per_country, len(g)), random_state=seed)
             for _, g in df.groupby("country", sort=True)]
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0]


# ---------------------------------------------------------------------------
# Segmenting one interview
# ---------------------------------------------------------------------------

def question_text(turn_text: str, section_index: int) -> str:
    """The question itself, without the interviewer's recap of the last answer.

    Main-question turns usually open by paraphrasing the previous answer
    ("So it acted as a filter... On the flip side, tell me about..."). Passing
    that recap to the extractor would leak the previous section's content, so
    keep only the text from the sentence that matched the section pattern.
    """
    sentences = _SENTENCE_END.split(turn_text.strip())
    pat = _PATTERNS[section_index]
    for i, s in enumerate(sentences):
        if pat.search(s):
            return " ".join(sentences[i:]).strip()
    return turn_text.strip()


def segment_interview(turns: Iterable[dict], max_skip: int = 2) -> List[dict]:
    """Split one interview's turns into question sections.

    Sections are matched in guide order, looking at most ``max_skip`` sections
    ahead, so a later question's wording used in passing ("anything else about
    that?") can't jump to the end and swallow the questions in between. With
    the default, one question the interviewer left out can be skipped.

    Returns a list of dicts with ``section``, ``question`` and ``answers``
    (list of participant turn texts) and the first/last turn index.
    """
    current = -1
    out: List[dict] = []
    for t in turns:
        role, text, idx = t["role"], t["text"] or "", int(t["idx"])
        if role == "assistant" and idx > 1:
            for k in range(current + 1, min(current + 1 + max_skip, len(SECTIONS))):
                if _PATTERNS[k].search(text):
                    current = k
                    out.append({
                        "section": SECTIONS[k].key,
                        "question": question_text(text, k),
                        "answers": [],
                        "first_turn": idx,
                        "last_turn": idx,
                    })
                    break
        elif role == "user" and current >= 0:
            out[-1]["answers"].append(text)
            out[-1]["last_turn"] = idx
    return out


def _split_answers(answers: List[str], budget: int) -> List[List[str]]:
    """Group answer turns into pieces whose joined length fits ``budget`` chars."""
    pieces, cur, size = [], [], 0
    for a in answers:
        a = a.strip()
        if not a:
            continue
        if cur and size + len(a) + 1 > budget:
            pieces.append(cur)
            cur, size = [], 0
        while len(a) > budget:  # a single very long turn: cut at a word boundary
            cut = a.rfind(" ", 0, budget)
            cut = cut if cut > budget // 2 else budget
            pieces.append([a[:cut].rstrip()])
            a = a[cut:].lstrip()
        cur.append(a)
        size += len(a) + 1
    if cur:
        pieces.append(cur)
    return pieces


def build_chunks(
    interviews: pd.DataFrame,
    sections: Optional[Sequence[str]] = None,
    min_answer_words: int = 8,
    include_question: bool = True,
    max_chars: int = VONGOLE_TEXT_CAP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn interviews into extraction chunks.

    Returns ``(chunks, coverage)``. ``chunks`` has one row per chunk with the
    ``text`` sent to the extractor; ``coverage`` has one row per interview
    recording which sections were found (for the data-quality check).

    Long sections are split at turn (or word) boundaries so that no answer
    text is lost to the extractor's input truncation (``max_chars``).
    """
    wanted = set(sections) if sections else set(SECTION_KEYS)
    rows, cov = [], []
    for r in interviews.itertuples(index=False):
        segs = segment_interview(r.turns)
        found = {s["section"] for s in segs}
        cov.append({"interview_id": r.id, "country": r.country, "language": r.language,
                    "n_sections": len(found), **{k: (k in found) for k in SECTION_KEYS}})
        cw = getattr(r, "content_warnings", None)
        cw = [] if cw is None else list(cw)
        for s in segs:
            if s["section"] not in wanted:
                continue
            words = sum(len(a.split()) for a in s["answers"])
            if words < min_answer_words:
                continue
            prefix = f"Question: {s['question']}\nAnswer: " if include_question else ""
            budget = max(200, max_chars - len(prefix))
            for p, piece in enumerate(_split_answers(s["answers"], budget)):
                answer = "\n".join(piece)
                rows.append({
                    "chunk_id": f"{r.id}::{s['section']}::{p}",
                    "interview_id": r.id,
                    "country": r.country,
                    "language": r.language,
                    "section": s["section"],
                    "section_label": SECTIONS[SECTION_KEYS.index(s["section"])].label,
                    "question": s["question"],
                    "answer": answer,
                    "answer_words": len(answer.split()),
                    "section_answer_words": words,
                    "first_turn": s["first_turn"],
                    "last_turn": s["last_turn"],
                    "content_warnings": "|".join(cw),
                    "text": prefix + answer,
                })
    return pd.DataFrame(rows), pd.DataFrame(cov)


def assign_pseudo_documents(
    interview_ids: Sequence[str],
    countries: Sequence[str],
    size: int = 50,
    seed: int = 42,
) -> pd.Series:
    """Randomly group interviews within each country into "pseudo-documents".

    Single interviews yield far fewer phrases than a report (and fewer than the
    50-phrase minimum used for the report distance map), so interviews are
    pooled into groups of ``size``. Several groups per country also show how
    much interview "documents" vary among themselves.
    """
    ids = pd.Series(list(interview_ids), name="interview_id")
    ctry = pd.Series(list(countries), index=ids.index)
    rng = np.random.default_rng(seed)
    out = pd.Series(index=ids.values, dtype=object, name="pseudo_doc")
    for c, idx in ctry.groupby(ctry).groups.items():
        members = ids.loc[idx].drop_duplicates().to_numpy()
        rng.shuffle(members)
        n_docs = max(1, len(members) // size)
        for j, m in enumerate(members):
            out[m] = f"interviews_{c}_{(j % n_docs) + 1:03d}"
    return out
