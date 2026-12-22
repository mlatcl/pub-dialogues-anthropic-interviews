"""Pick participant quotes for report clusters and lenses, and for gaps.

Quotes are chosen by the pipeline, not by hand: for each cluster, the interview
answers whose extracted phrases sit closest to the cluster centre (most typical
first), at most one per interview. They are candidates for a human to read and
choose from, not finished evidence.

Interviews with content warnings are skipped by default. Do not try to identify
participants; cite quotes by interview ID only, per the dataset's terms.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def excerpt(text: str, max_words: int = 80) -> str:
    """First ``max_words`` words, cut at a sentence end where possible."""
    words = str(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    cut = " ".join(words[:max_words])
    m = list(re.finditer(r"[.!?](\s|$)", cut))
    if m and m[-1].end() > len(cut) * 0.5:
        return cut[:m[-1].end()].strip() + " …"
    return cut + " …"


def _eligible(phrases: pd.DataFrame, exclude_content_warnings: bool) -> pd.DataFrame:
    df = phrases
    if exclude_content_warnings and "content_warnings" in df:
        df = df[df["content_warnings"].fillna("") == ""]
    return df


def cluster_quotes(phrases: pd.DataFrame, chunks: pd.DataFrame, kind: str,
                   labels: Dict[int, str], per_cluster: int = 5,
                   clusters: Optional[Sequence[int]] = None,
                   exclude_content_warnings: bool = True,
                   max_words: int = 80) -> pd.DataFrame:
    """Most typical interview answers for each cluster (one per interview)."""
    df = _eligible(phrases, exclude_content_warnings)
    if clusters is not None:
        df = df[df["cluster_id"].isin(list(clusters))]
    ans = chunks.set_index("chunk_id")[["question", "answer"]]
    df = (df.sort_values("similarity", ascending=False)
            .drop_duplicates(["cluster_id", "interview_id"])
            .groupby("cluster_id", group_keys=False).head(per_cluster)
            .join(ans, on="chunk_id"))
    df = df.assign(cluster_label=df["cluster_id"].map(labels),
                   excerpt=df["answer"].map(lambda t: excerpt(t, max_words)))
    cols = ["cluster_id", "cluster_label", "similarity", kind, "interview_id", "country",
            "section_label", "question", "excerpt", "answer"]
    return df[cols].sort_values(["cluster_id", "similarity"], ascending=[True, False]).reset_index(drop=True)


def lens_quotes(phrases: pd.DataFrame, chunks: pd.DataFrame, kind: str,
                labels: Dict[int, str], lens_weights: np.ndarray, lens_names: Sequence[str],
                clusters_per_lens: int = 3, per_cluster: int = 2, min_weight: float = 0.2,
                exclude_content_warnings: bool = True) -> pd.DataFrame:
    """For each lens, quotes from the clusters that contribute most to it in the interviews.

    A cluster's contribution to a lens is (interview phrases in the cluster) x
    (its lens membership weight). Lens weights are soft and, for benefits,
    fairly diffuse, so clusters with weight below ``min_weight`` are ignored to
    keep quotes clearly on-lens.
    """
    counts = phrases["cluster_id"].value_counts().reindex(range(lens_weights.shape[0])).fillna(0)
    out = []
    for j, lens in enumerate(lens_names):
        w = lens_weights[:, j]
        contrib = pd.Series(counts.to_numpy() * w * (w >= min_weight))
        top = contrib[contrib > 0].sort_values(ascending=False).head(clusters_per_lens).index.tolist()
        if not top:
            continue
        q = cluster_quotes(phrases, chunks, kind, labels, per_cluster, clusters=top,
                           exclude_content_warnings=exclude_content_warnings)
        q.insert(0, "lens", lens)
        out.append(q)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def far_phrase_groups(phrases: pd.DataFrame, embeddings: np.ndarray, threshold: float,
                      chunks: pd.DataFrame, kind: str, n_groups: int = 10,
                      examples: int = 5, seed: int = 42,
                      exclude_content_warnings: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group interview phrases that sit far from every report cluster.

    "Far" means best cosine similarity to any report centre below
    ``threshold`` (set from the report phrases' own spread). These are
    candidates for themes the dialogue reports do not record. Returns
    ``(groups, examples)``: group sizes with their most central phrases, and
    example answers per group.
    """
    from sklearn.cluster import KMeans

    far = phrases["best_similarity"].to_numpy() < threshold
    if far.sum() < n_groups:
        return pd.DataFrame(), pd.DataFrame()
    F = phrases[far].copy()
    X = embeddings[far]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    km = KMeans(n_clusters=n_groups, random_state=seed, n_init=10).fit(X)
    C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    F["far_group"] = km.labels_
    F["group_similarity"] = (X * C[km.labels_]).sum(axis=1)

    groups = []
    for g, sub in F.groupby("far_group"):
        top = sub.sort_values("group_similarity", ascending=False)[kind].drop_duplicates().head(8)
        groups.append({"far_group": g, "n_phrases": len(sub),
                       "n_interviews": sub["interview_id"].nunique(),
                       "share_of_all_phrases": len(sub) / len(phrases),
                       "central_phrases": "; ".join(top)})
    groups = pd.DataFrame(groups).sort_values("n_phrases", ascending=False).reset_index(drop=True)

    E = _eligible(F, exclude_content_warnings)
    ans = chunks.set_index("chunk_id")[["question", "answer"]]
    ex = (E.sort_values("group_similarity", ascending=False)
           .drop_duplicates(["far_group", "interview_id"])
           .groupby("far_group", group_keys=False).head(examples)
           .join(ans, on="chunk_id"))
    ex["excerpt"] = ex["answer"].map(excerpt)
    ex = ex[["far_group", kind, "best_similarity", "interview_id", "country",
             "section_label", "question", "excerpt"]]
    return groups, ex.reset_index(drop=True)


def quotes_markdown(quotes: pd.DataFrame, kind: str, title: str, group_col: str = "cluster_label") -> str:
    """Readable quote pack (for sharing with co-authors before choosing quotes)."""
    lines = [f"# {title}", "",
             "Candidate quotes selected by similarity to each report cluster. "
             "Participants' own words from the Anthropic 'Your thoughts on AI' release "
             "(CC BY 4.0); cite by interview ID only.", ""]
    keys = [c for c in ["lens", group_col] if c in quotes]
    for key, sub in quotes.groupby(keys, sort=False):
        head = " — ".join(map(str, key if isinstance(key, tuple) else (key,)))
        lines += [f"## {head}", ""]
        for r in sub.itertuples(index=False):
            lines.append(f"- **{getattr(r, kind)}** ({r.section_label}; {r.interview_id}, "
                         f"similarity {r.similarity:.2f})")
            lines.append(f"  > {r.excerpt}")
        lines.append("")
    return "\n".join(lines)
