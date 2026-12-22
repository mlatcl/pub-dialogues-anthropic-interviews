"""Linked evaluations: where a participant explicitly connects a benefit and a concern.

The report pipeline extracts concerns and benefits as separate phrases, so it
cannot represent how people relate them, for example "faster development, but I
lost understanding of my own codebase". This module extracts such links, one
LLM call per interview. It checks each link against the transcript and places
both halves on the report run's frozen clusters, so the links become a
benefit-lens x concern-lens matrix.

Three guards matter for interpretation:

* The interview guide asks for a good story and then a bad one, so both
  appearing in an interview is designed in. The prompt asks only for links
  the participant states, and the matrix is compared with a co-mention
  baseline (all benefit x concern pairs within the same interview) and with
  independence (the matrix's own margins).
* Every link must quote the participant verbatim. Quotes are checked against
  the transcript, and links whose evidence is not found are dropped.
* Benefit and concern phrases are placed on the report pipeline's clusters,
  so they are asked for in the same short, technology-neutral style.
* Results need hand validation (``validation_sheet``) before being reported.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .access import SECTIONS, SECTION_KEYS, segment_interview
from .extract import PRODUCT_WORDS, _retry, find_term

LINK_TYPES = {
    "same_mechanism": "the benefit and the harm arise from the same use or capability",
    "conditional": "the benefit holds only under certain conditions of use",
    "distributional": "one person's or group's gain is another's cost",
    "collective": "individually sensible use adds up to a worse collective outcome",
    "over_time": "a short-term benefit undermines a longer-term one (or the conditions for it)",
    "changes_value": "automating the activity changes or removes what made it worth doing",
    "other": "a clear link that fits none of the above",
}
RESPONSE_TYPES = {
    "boundary": "a line on what they will or won't use AI for",
    "verification": "a checking or review practice",
    "changed_practice": "another change in how they work or use AI",
    "wants_institutional": "a response they want from companies, employers or government",
    "none": "no response described",
}
BASES = {"own_experience", "others_experience", "speculation"}

SYSTEM_MSG = ("You analyse interview transcripts for a social science study. You extract only "
              "what participants themselves say, and quote them exactly.")

LINKED_PROMPT = """Below are a participant's answers from an interview about AI in their life.

Find every place where the PARTICIPANT explicitly connects a BENEFIT of AI with a CONCERN about AI: for example, the same use helps and harms; a benefit only holds under certain conditions; one person's gain is another's cost; individually sensible use adds up to a worse collective outcome; a short-term gain undermines something longer-term; or automating an activity removes what made it worth doing.

STRICT RULES:
1. Only links the participant states or clearly implies in their own reasoning ("but", "which means", "only if", "the problem is that it also..."). Do NOT pair a benefit and a concern just because both appear in the interview. The interview deliberately asks for good and bad experiences separately, so most interviews contain both without linking them.
2. The interviewer's words are context only. Never use them as evidence.
3. Write "benefit" and "concern" as short general phrases (3-10 words) that could apply to ANY technology: remove all technology-specific references (AI, Claude, ChatGPT, coding agent, etc.). Examples: "faster software development" / "loss of understanding of own work"; "accessible expert advice" / "misplaced trust in confident answers".
4. "evidence" must be 1-2 passages copied EXACTLY from the participant's answers (same words, same spelling, including typos), each a contiguous span of at most 60 words. No paraphrase, no ellipses inside a span.
5. If they describe how they handle the tension (a rule, a boundary, a checking habit, a change in practice, or something they want institutions to do), summarise it in "response"; otherwise null.

For each link return:
- "benefit": general phrase
- "concern": general phrase
- "link_type": one of same_mechanism, conditional, distributional, collective, over_time, changes_value, other
- "relationship": one sentence, in your words, on how the participant connects them
- "response": short summary or null
- "response_type": one of boundary, verification, changed_practice, wants_institutional, none
- "basis": one of own_experience, others_experience, speculation
- "evidence": list of 1-2 exact quotes

Return JSON only: {{"links": [ ... ]}}. If there are no explicit links, return {{"links": []}}.

Interview:
{text}"""


def _report_variant(prompt: str) -> str:
    """Same task, worded for a paragraph of a dialogue synthesis report."""
    return (prompt
            .replace("Below are a participant's answers from an interview about AI in their life.",
                     "Below is a paragraph from a report summarising what members of the public said "
                     "in a public dialogue about a technology.")
            .replace("Find every place where the PARTICIPANT explicitly connects a BENEFIT of AI with a CONCERN about AI",
                     "Find every place where the paragraph reports participants explicitly connecting a "
                     "BENEFIT of the technology with a CONCERN about it")
            .replace("1. Only links the participant states or clearly implies in their own reasoning",
                     "1. Only links the paragraph attributes to participants' reasoning")
            .replace("The interview deliberately asks for good and bad experiences separately, so most "
                     "interviews contain both without linking them.",
                     "Reports often list benefits and concerns side by side without linking them.")
            .replace("2. The interviewer's words are context only. Never use them as evidence.",
                     "2. Ignore descriptions of the dialogue's method or process.")
            .replace("1-2 passages copied EXACTLY from the participant's answers",
                     "1-2 passages copied EXACTLY from the paragraph")
            .replace("If they describe how they handle the tension (a rule, a boundary, a checking habit, "
                     "a change in practice, or something they want institutions to do)",
                     "If participants are reported proposing how the tension should be handled (a rule, "
                     "a boundary, a safeguard, a change in practice, or something institutions should do)")
            .replace("Interview:\n{text}", "Paragraph:\n{text}"))


LINKED_PROMPT_REPORT = _report_variant(LINKED_PROMPT)


# ---------------------------------------------------------------------------
# Input text
# ---------------------------------------------------------------------------

def interview_text(turns, max_chars: int = 14000) -> tuple[str, str, bool]:
    """Format one interview for the linked prompt.

    Returns ``(text_for_model, participant_text, truncated)``. The model sees
    each main question followed by the participant's answers. The
    participant-only text is what evidence is checked against.
    """
    parts, participant = [], []
    for s in segment_interview(turns):
        label = SECTIONS[SECTION_KEYS.index(s["section"])].label
        ans = "\n".join(a.strip() for a in s["answers"] if a and a.strip())
        if not ans:
            continue
        parts.append(f"[{label}]\nInterviewer: {s['question']}\nParticipant: {ans}")
        participant.append(ans)
    text = "\n\n".join(parts)
    truncated = len(text) > max_chars
    return text[:max_chars], "\n".join(participant), truncated


# ---------------------------------------------------------------------------
# Parsing and evidence checks
# ---------------------------------------------------------------------------

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                         "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def normalise(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).translate(_QUOTES).lower()
    return re.sub(r"\s+", " ", s).strip()


def check_evidence(evidence: Sequence[str], source: str) -> str:
    """'verified' if every quote is in the participant's text (ignoring case,
    whitespace and curly quotes), 'partial' if some are, else 'failed'."""
    src = normalise(source)
    quotes = [normalise(q).strip(" .\"'") for q in (evidence or []) if str(q).strip()]
    if not quotes:
        return "failed"
    hits = [q in src for q in quotes]
    return "verified" if all(hits) else ("partial" if any(hits) else "failed")


def parse_links(content: Optional[str]) -> List[dict]:
    """Parse the model's JSON. Unknown enum values become 'other'/'none'."""
    if not content:
        return []
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    data = json.loads(m.group(0))
    links = data.get("links", []) if isinstance(data, dict) else []
    out = []
    for l in links:
        if not isinstance(l, dict) or not l.get("benefit") or not l.get("concern"):
            continue
        ev = l.get("evidence") or []
        ev = [ev] if isinstance(ev, str) else [str(e) for e in ev][:2]
        out.append({
            "benefit": str(l["benefit"]).strip(),
            "concern": str(l["concern"]).strip(),
            "link_type": l.get("link_type") if l.get("link_type") in LINK_TYPES else "other",
            "relationship": str(l.get("relationship") or "").strip(),
            "response": (str(l["response"]).strip() if l.get("response") not in (None, "", "null") else None),
            "response_type": l.get("response_type") if l.get("response_type") in RESPONSE_TYPES else "none",
            "basis": l.get("basis") if l.get("basis") in BASES else "speculation",
            "evidence": ev,
        })
    return out


def has_tech_word(phrase: str, tech_words: Sequence[str] = PRODUCT_WORDS) -> bool:
    """True if the phrase names a product or (when passed) a pipeline tech word."""
    return find_term(phrase, tech_words) is not None


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def make_json_completer(model: str, temperature: Optional[float] = 0.0, max_tokens: int = 2500,
                        limiter=None) -> Callable[[list], str]:
    """OpenAI chat completion asking for a JSON object, with rate limiting and retries."""
    from openai import OpenAI

    client = OpenAI()

    def complete(messages: list) -> str:
        kwargs = {"max_tokens": max_tokens, "response_format": {"type": "json_object"}}
        if temperature is not None:
            kwargs["temperature"] = temperature

        def call():
            if limiter is not None:
                limiter.wait()
            r = client.chat.completions.create(model=model, messages=messages, **kwargs)
            return r.choices[0].message.content

        return _retry(call)

    return complete


def extract_links(item_id: str, text: str, source_text: str, complete: Callable[[list], str],
                  prompt: str = LINKED_PROMPT) -> dict:
    """One call: links for one interview (or report chunk), with evidence checked."""
    messages = [{"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": prompt.format(text=text)}]
    try:
        links = parse_links(complete(messages))
        for l in links:
            l["evidence_status"] = check_evidence(l["evidence"], source_text)
        return {"item_id": item_id, "links": links, "error": None}
    except Exception as exc:
        return {"item_id": item_id, "links": [], "error": f"{type(exc).__name__}: {exc}"}


def run_links(items: pd.DataFrame, cache_path, complete, max_workers: int = 5,
              progress: bool = True, prompt: str = LINKED_PROMPT) -> Dict[str, dict]:
    """``items`` needs ``item_id``, ``text`` and ``source_text``. Cached and resumable."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from pathlib import Path

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done: Dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["item_id"]] = rec
    todo = [r for r in items.itertuples(index=False)
            if r.item_id not in done or done[r.item_id].get("error")]
    if not todo:
        return done
    bar = None
    if progress:
        from tqdm.auto import tqdm
        bar = tqdm(total=len(todo), desc="Extracting links")
    lock = threading.Lock()
    with open(cache_path, "a") as f, ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(extract_links, r.item_id, r.text, r.source_text, complete, prompt)
                for r in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done[rec["item_id"]] = rec
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    return done


def links_table(records: Dict[str, dict], items: pd.DataFrame,
                tech_words: Sequence[str] = PRODUCT_WORDS) -> pd.DataFrame:
    """One row per extracted link, with item metadata and quality flags."""
    meta = items.set_index("item_id").drop(columns=["text", "source_text"], errors="ignore")
    rows = []
    for iid in items["item_id"]:
        rec = records.get(iid)
        if not rec or rec.get("error"):
            continue
        for j, l in enumerate(rec["links"]):
            rows.append({"link_id": f"{iid}::L{j}", "item_id": iid, **l,
                         "evidence": " || ".join(l["evidence"]),
                         "tech_word": has_tech_word(l["benefit"], tech_words)
                         or has_tech_word(l["concern"], tech_words)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.join(meta, on="item_id")


# ---------------------------------------------------------------------------
# Lens matrix and baselines
# ---------------------------------------------------------------------------

def lens_matrix(benefit_clusters: Sequence[int], concern_clusters: Sequence[int],
                W_benefit: np.ndarray, W_concern: np.ndarray) -> np.ndarray:
    """Sum over links of (benefit lens weights) outer (concern lens weights).

    Uses the run's soft lens membership, so a link whose benefit cluster is
    split 60/40 between two lenses contributes 0.6 and 0.4.
    """
    B = W_benefit[np.asarray(benefit_clusters, int)]      # (n, Lb)
    C = W_concern[np.asarray(concern_clusters, int)]      # (n, Lc)
    return B.T @ C


def comention_matrix(benefit_phrases: pd.DataFrame, concern_phrases: pd.DataFrame,
                     W_benefit: np.ndarray, W_concern: np.ndarray,
                     interviews: Optional[Sequence[str]] = None) -> np.ndarray:
    """Baseline: every benefit x concern pair within the same interview.

    Each interview contributes (its benefit lens profile) outer (its concern lens
    profile), weighted equally, from the separately extracted phrases (notebooks
    01-02). It shows which lens pairs co-occur because of what interviews
    contain, whether or not anyone links them.
    """
    bp = benefit_phrases.groupby("interview_id")["cluster_id"].apply(list)
    cp = concern_phrases.groupby("interview_id")["cluster_id"].apply(list)
    ids = bp.index.intersection(cp.index)
    if interviews is not None:
        ids = ids.intersection(pd.Index(interviews))
    M = np.zeros((W_benefit.shape[1], W_concern.shape[1]))
    for i in ids:
        M += np.outer(W_benefit[bp[i]].mean(axis=0), W_concern[cp[i]].mean(axis=0))
    return M


def lift_tables(observed: np.ndarray, comention: Optional[np.ndarray],
                benefit_lenses: Sequence[str], concern_lenses: Sequence[str]) -> Dict[str, pd.DataFrame]:
    """Observed shares, and lift against independence and against co-mention.

    * vs independence: observed share / (row share x column share) of the same
      matrix. Above 1 means this benefit lens is linked to this concern lens more
      often than their overall frequencies predict.
    * vs co-mention: observed share / co-mention share. Above 1 means people
      link this pair more than the pair simply turns up together in interviews.
    """
    O = observed / observed.sum()
    indep = np.outer(O.sum(1), O.sum(0))
    out = {"share": pd.DataFrame(O, index=benefit_lenses, columns=concern_lenses),
           "lift_vs_independence": pd.DataFrame(np.divide(O, indep, out=np.full_like(O, np.nan), where=indep > 0),
                                                index=benefit_lenses, columns=concern_lenses)}
    if comention is not None and comention.sum() > 0:
        E = comention / comention.sum()
        out["comention_share"] = pd.DataFrame(E, index=benefit_lenses, columns=concern_lenses)
        out["lift_vs_comention"] = pd.DataFrame(np.divide(O, E, out=np.full_like(O, np.nan), where=E > 0),
                                                index=benefit_lenses, columns=concern_lenses)
    return out


def bootstrap_lift(links: pd.DataFrame, W_benefit: np.ndarray, W_concern: np.ndarray,
                   n_boot: int = 500, seed: int = 42, group_col: str = "item_id") -> Dict[str, np.ndarray]:
    """Bootstrap over interviews: 2.5/97.5% bounds for share and lift vs independence."""
    rng = np.random.default_rng(seed)
    groups = links.groupby(group_col).indices
    keys = list(groups)
    shares, lifts = [], []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[k]] for k in pick])
        sub = links.iloc[idx]
        M = lens_matrix(sub["benefit_cluster"], sub["concern_cluster"], W_benefit, W_concern)
        O = M / M.sum()
        ind = np.outer(O.sum(1), O.sum(0))
        shares.append(O)
        lifts.append(np.divide(O, ind, out=np.full_like(O, np.nan), where=ind > 0))
    S, L = np.array(shares), np.array(lifts)
    return {"share_lo": np.nanpercentile(S, 2.5, axis=0), "share_hi": np.nanpercentile(S, 97.5, axis=0),
            "lift_lo": np.nanpercentile(L, 2.5, axis=0), "lift_hi": np.nanpercentile(L, 97.5, axis=0)}


def top_cells(tables: Dict[str, pd.DataFrame], links: pd.DataFrame, W_benefit: np.ndarray,
              W_concern: np.ndarray, boot: Optional[Dict[str, np.ndarray]] = None,
              n: int = 12, min_links: float = 5.0) -> pd.DataFrame:
    """Lens pairs ranked by weighted link count, with lifts and CIs."""
    M = lens_matrix(links["benefit_cluster"], links["concern_cluster"], W_benefit, W_concern)
    bl, cl = list(tables["share"].index), list(tables["share"].columns)
    rows = []
    for i, b in enumerate(bl):
        for j, c in enumerate(cl):
            if M[i, j] < min_links:
                continue
            r = {"benefit_lens": b, "concern_lens": c, "weighted_links": M[i, j],
                 "share": tables["share"].iat[i, j],
                 "lift_vs_independence": tables["lift_vs_independence"].iat[i, j]}
            if "lift_vs_comention" in tables:
                r["lift_vs_comention"] = tables["lift_vs_comention"].iat[i, j]
            if boot is not None:
                r["lift_lo"], r["lift_hi"] = boot["lift_lo"][i, j], boot["lift_hi"][i, j]
            rows.append(r)
    cols = ["benefit_lens", "concern_lens", "weighted_links", "share", "lift_vs_independence"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values("weighted_links", ascending=False).head(n).reset_index(drop=True)


def cell_examples(links: pd.DataFrame, W_benefit: np.ndarray, W_concern: np.ndarray,
                  benefit_lens_idx: int, concern_lens_idx: int, n: int = 5,
                  exclude_content_warnings: bool = True) -> pd.DataFrame:
    """Links that sit most squarely in one lens-pair cell (highest joint weight)."""
    df = links
    if exclude_content_warnings and "content_warnings" in df:
        df = df[df["content_warnings"].fillna("") == ""]
    w = (W_benefit[df["benefit_cluster"].to_numpy(int), benefit_lens_idx]
         * W_concern[df["concern_cluster"].to_numpy(int), concern_lens_idx])
    df = df.assign(cell_weight=w).sort_values("cell_weight", ascending=False)
    df = df.drop_duplicates("item_id").head(n)
    return df[["item_id", "cell_weight", "benefit", "concern", "link_type", "relationship",
               "response", "basis", "evidence"]]


# ---------------------------------------------------------------------------
# Hand validation
# ---------------------------------------------------------------------------

VALIDATION_COLUMNS = [
    "coder", "link_is_real (y/n)", "benefit_phrase_ok (y/n)", "concern_phrase_ok (y/n)",
    "link_type_ok (y/n)", "notes",
]


def validation_sheet(items: pd.DataFrame, links: pd.DataFrame, n: int = 60, seed: int = 42
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two sheets for hand-coding a random sample of interviews.

    * ``links``: every extracted link in the sample, with blank columns to judge
      each one (precision).
    * ``interviews``: the participant's full answers, with a column for links the
      model missed (recall). Coders should read the interview before looking at
      the extracted links.
    """
    sample = items.sample(n=min(n, len(items)), random_state=seed)
    ids = set(sample["item_id"])
    L = links[links["item_id"].isin(ids)][["link_id", "item_id", "benefit", "concern", "link_type",
                                           "relationship", "response", "basis", "evidence",
                                           "evidence_status"]].copy()
    for c in VALIDATION_COLUMNS:
        L[c] = ""
    I = sample[["item_id", "source_text"]].rename(columns={"source_text": "participant_answers"}).copy()
    I["n_links_extracted"] = I["item_id"].map(links.groupby("item_id").size()).fillna(0).astype(int)
    I["coder"] = ""
    I["missed_links (describe each)"] = ""
    I["n_missed_links"] = ""
    return L.reset_index(drop=True), I.reset_index(drop=True)


def score_validation(coded_links: pd.DataFrame, coded_interviews: pd.DataFrame) -> dict:
    """Precision and recall from a completed validation sheet."""
    yes = coded_links["link_is_real (y/n)"].astype(str).str.strip().str.lower().str.startswith("y")
    judged = coded_links["link_is_real (y/n)"].astype(str).str.strip() != ""
    tp = int(yes[judged].sum())
    missed = pd.to_numeric(coded_interviews["n_missed_links"], errors="coerce").fillna(0).sum()
    out = {"links_judged": int(judged.sum()), "true_links": tp,
           "precision": tp / judged.sum() if judged.sum() else float("nan"),
           "missed_links": int(missed),
           "recall": tp / (tp + missed) if (tp + missed) else float("nan")}
    for col in ["benefit_phrase_ok (y/n)", "concern_phrase_ok (y/n)", "link_type_ok (y/n)"]:
        v = coded_links.loc[yes & judged, col].astype(str).str.strip().str.lower()
        v = v[v != ""]
        out[col.split(" ")[0] + "_rate"] = v.str.startswith("y").mean() if len(v) else float("nan")
    return out
