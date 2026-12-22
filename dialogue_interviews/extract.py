"""Extract concern/benefit phrases from interview chunks, and embed them.

Extraction calls vongole's ``llm_extract_phrases``, the same function the
dods-pub-dialogue 02_extract stage calls, with the arguments that stage
declares (see ``dods.DodsPipeline.extract_kwargs``). Prompt rendering, the
system message, input truncation, the 3-10 word rule, the item limit and the
default temperature are therefore identical, including anything Neil changes.

Two interview-specific steps follow, both recorded:

* **Product names** (Claude, ChatGPT, ...) are filtered out. Reports rarely
  name products; interviews often do, and a product name in a phrase would
  pull its embedding towards nothing in the report clusters.
* **Neil's tech-word list** is applied only if ``apply_dods_tech_filter`` is
  set. His stages declare the list but, at the commit checked, do not apply
  it, so applying it here would treat interviews differently from reports.

Both API steps cache to disk and resume.
"""

from __future__ import annotations

import json
import logging
import random
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .dods import KINDS, DodsPipeline

logger = logging.getLogger(__name__)

PRODUCT_WORDS: List[str] = [
    "claude", "anthropic", "chatgpt", "gpt", "openai", "gemini", "copilot", "fable", "mythos",
    "llm", "llms", "chatbot", "chatbots", "grok", "perplexity", "deepseek", "midjourney",
]


def _pattern(term: str) -> re.Pattern:
    # Same matching rule as dods-pub-dialogue analysis.tech_filter.
    parts = re.split(r"[\s-]+", term.strip())
    inner = r"[\s-]+".join(re.escape(p) for p in parts if p)
    return re.compile(rf"(?<!\w){inner}(?!\w)", re.IGNORECASE)


def find_term(phrase: str, terms: Sequence[str]) -> Optional[str]:
    for t in terms:
        if _pattern(t).search(str(phrase)):
            return t
    return None


# ---------------------------------------------------------------------------
# API access
# ---------------------------------------------------------------------------

class RateLimiter:
    """At most ``calls`` requests in any ``window`` seconds, across threads."""

    def __init__(self, calls: int = 450, window: float = 60.0):
        self.calls, self.window = calls, window
        self._t: deque = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._t and now - self._t[0] > self.window:
                    self._t.popleft()
                if len(self._t) < self.calls:
                    self._t.append(now)
                    return
                sleep = self.window - (now - self._t[0]) + 0.01
            time.sleep(sleep)


def _retry(fn, max_retries: int = 5):
    import openai

    delay = 1.0
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError):
            if attempt == max_retries:
                raise
            time.sleep(random.uniform(0, delay))
            delay = min(delay * 2, 60.0)


def make_complete(limiter: Optional[RateLimiter] = None) -> Callable[..., str]:
    """A ``complete`` for vongole: same request as vongole's default, plus rate
    limiting and retries. Signature: ``complete(prompt, *, model, temperature,
    system_prompt=None, max_tokens=None, **kwargs) -> str``."""
    from openai import OpenAI

    client = OpenAI()

    def complete(prompt: str, *, model: str, temperature: float, system_prompt: Optional[str] = None,
                 max_tokens: Optional[int] = None, **kwargs) -> str:
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else [])
        messages.append({"role": "user", "content": prompt})

        def call():
            if limiter is not None:
                limiter.wait()
            r = client.chat.completions.create(model=model, messages=messages,
                                               temperature=temperature, max_tokens=max_tokens,
                                               **kwargs)
            return r.choices[0].message.content or ""

        return _retry(call)

    return complete


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_chunk(row: dict, kind: str, pipe: DodsPipeline, complete: Callable[..., str],
                  apply_dods_tech_filter: bool = False) -> dict:
    """One chunk, one kind, through vongole's llm_extract_phrases."""
    from vongole.functions.phrases import llm_extract_phrases

    kw = pipe.extract_kwargs(kind, row)
    text = kw.pop("text")
    try:
        payload, phrases = llm_extract_phrases(text, complete=complete, **kw)
        retained, dropped = [], []
        terms = PRODUCT_WORDS + (pipe.tech_words if apply_dods_tech_filter else [])
        for p in phrases:
            hit = find_term(p["phrase"], terms)
            (dropped.append([p["phrase"], hit]) if hit else retained.append(p["phrase"]))
        rec = {"payload": payload.get(kind, ""), "retained": retained, "dropped": dropped,
               "n_vongole": len(phrases), "error": None}
    except Exception as exc:  # recorded and retried on the next run
        logger.warning("chunk %s: %s", row.get("unit_id"), type(exc).__name__)
        rec = {"payload": "", "retained": [], "dropped": [], "n_vongole": 0,
               "error": f"{type(exc).__name__}: {exc}"}
    rec.update({"chunk_id": row["unit_id"], "kind": kind})
    return rec


def _read_cache(path: Path) -> Dict[str, dict]:
    done: Dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["chunk_id"]] = rec
    return done


def chunk_row(r) -> dict:
    """Fields a dods 02_extract row provides, filled from an interview chunk."""
    return {"text": r.text, "unit_id": r.chunk_id, "doc_id": r.interview_id,
            "filename": r.interview_id, "technology": "Interviews", "year": 2026}


def run_extraction(chunks: pd.DataFrame, kind: str, cache_path: Path, pipe: DodsPipeline,
                   complete: Callable[..., str], max_workers: int = 5,
                   apply_dods_tech_filter: bool = False, progress: bool = True) -> Dict[str, dict]:
    """Extract phrases for every chunk not already cached without error."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done = _read_cache(cache_path)
    todo = [chunk_row(r) for r in chunks.itertuples(index=False)
            if r.chunk_id not in done or done[r.chunk_id].get("error")]
    if not todo:
        return done
    bar = None
    if progress:
        from tqdm.auto import tqdm
        bar = tqdm(total=len(todo), desc=f"Extracting {kind}s")
    lock = threading.Lock()
    with open(cache_path, "a") as f, ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(extract_chunk, row, kind, pipe, complete, apply_dods_tech_filter)
                for row in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done[rec["chunk_id"]] = rec
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    return done


def phrases_table(records: Dict[str, dict], chunks: pd.DataFrame, kind: str) -> pd.DataFrame:
    """One row per retained phrase, joined to chunk metadata."""
    meta = chunks.set_index("chunk_id")
    rows = []
    for cid in chunks["chunk_id"]:
        rec = records.get(cid)
        if not rec or rec.get("error"):
            continue
        for j, p in enumerate(rec["retained"]):
            rows.append({"phrase_id": f"{cid}::{kind[0]}{j}", "chunk_id": cid, kind: p})
    df = pd.DataFrame(rows, columns=["phrase_id", "chunk_id", kind])
    cols = ["interview_id", "country", "language", "section", "section_label", "content_warnings"]
    return df.join(meta[cols], on="chunk_id")


def yield_summary(records: Dict[str, dict], chunks: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Per-section extraction yield."""
    recs = pd.DataFrame([records[c] for c in chunks["chunk_id"] if c in records])
    if recs.empty:
        return pd.DataFrame()
    recs = recs.merge(chunks[["chunk_id", "section"]], on="chunk_id")
    recs["n_phrases"] = recs["retained"].map(len)
    recs["n_dropped"] = recs["dropped"].map(len)
    recs["no_phrase"] = recs["n_vongole"] == 0
    return (recs.groupby("section")
            .agg(chunks=("chunk_id", "size"),
                 errors=("error", lambda s: s.notna().sum()),
                 no_phrase=("no_phrase", "sum"),
                 phrases=("n_phrases", "sum"),
                 dropped_terms=("n_dropped", "sum"),
                 mean_per_chunk=("n_phrases", "mean"))
            .assign(kind=kind)
            .reset_index())


# ---------------------------------------------------------------------------
# Embeddings (cached by phrase text)
# ---------------------------------------------------------------------------

class EmbeddingCache:
    """Text -> vector store saved as ``<stem>.npy`` + ``<stem>.texts.json``."""

    def __init__(self, stem: Path):
        self.stem = Path(stem)
        self.npy = self.stem.with_suffix(".npy")
        self.txt = self.stem.with_suffix(".texts.json")
        if self.npy.exists() and self.txt.exists():
            self.vectors = np.load(self.npy)
            self.texts = json.loads(self.txt.read_text())
        else:
            self.vectors, self.texts = None, []
        self.index = {t: i for i, t in enumerate(self.texts)}

    def missing(self, texts: Iterable[str]) -> List[str]:
        return list(dict.fromkeys(t for t in texts if t not in self.index))

    def add(self, texts: List[str], vecs: np.ndarray) -> None:
        vecs = np.asarray(vecs, dtype=np.float32)
        self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])
        for t in texts:
            self.index[t] = len(self.texts)
            self.texts.append(t)

    def save(self) -> None:
        self.stem.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.npy, self.vectors)
        self.txt.write_text(json.dumps(self.texts))

    def get(self, texts: Sequence[str]) -> np.ndarray:
        return self.vectors[[self.index[t] for t in texts]]


def embed_texts(texts: Sequence[str], cache: EmbeddingCache, pipe: DodsPipeline,
                batch_size: int = 100, limiter: Optional[RateLimiter] = None,
                progress: bool = True) -> np.ndarray:
    """Embed with the pipeline's model, L2-normalised if the pipeline does so."""
    todo = cache.missing(texts)
    if todo:
        from openai import OpenAI

        client = OpenAI()
        rng = range(0, len(todo), batch_size)
        if progress:
            from tqdm.auto import tqdm
            rng = tqdm(rng, desc="Embedding")
        for n, i in enumerate(rng):
            batch = todo[i:i + batch_size]

            def call():
                if limiter is not None:
                    limiter.wait()
                return client.embeddings.create(model=pipe.embedding_model, input=batch)

            resp = _retry(call)
            X = np.array([d.embedding for d in resp.data], dtype=float)
            if pipe.l2_normalise:
                X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            cache.add(batch, X)
            if n % 20 == 0:
                cache.save()
        cache.save()
    return cache.get(list(texts))
