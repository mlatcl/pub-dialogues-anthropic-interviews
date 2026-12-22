"""Place new phrases onto a report run's frozen clusters (no re-clustering).

Two assignment rules:

* ``"kmeans"`` — nearest raw centroid in Euclidean distance on L2-normalised
  embeddings. This is k-means' own rule, so it reproduces the report run's
  assignments exactly. Needs the raw (un-normalised) member means, which are
  available when centroids are rebuilt from embeddings.
* ``"cosine"`` — highest cosine similarity to the normalised centroids, which
  is what the run saved to ``checkpoints/``. Because k-means centres have
  slightly different lengths, this can disagree with k-means for phrases near
  a boundary; the sanity check reports how often.

The cosine similarity of each phrase to its cluster's centre is also kept: it
ranks quotes (most typical first) and flags phrases that sit far from every
report theme.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def assign(embeddings: np.ndarray, centroids: np.ndarray,
           centroids_raw: Optional[np.ndarray] = None, rule: str = "auto",
           batch: int = 4096) -> pd.DataFrame:
    """Assign each embedding to a cluster.

    Returns a DataFrame with ``cluster_id``, ``similarity`` (cosine to the
    assigned centre), ``best_similarity`` (highest cosine to any centre),
    ``second_similarity`` and ``rule``.
    """
    if rule == "auto":
        rule = "kmeans" if centroids_raw is not None else "cosine"
    if rule == "kmeans" and centroids_raw is None:
        raise ValueError("rule='kmeans' needs centroids_raw (rebuilt member means)")
    C = l2(centroids)
    R = np.asarray(centroids_raw, dtype=np.float64) if centroids_raw is not None else None
    rows = []
    for i in range(0, len(embeddings), batch):
        X = l2(embeddings[i:i + batch])
        S = X @ C.T
        if rule == "kmeans":
            # argmin ||x - r||^2 = argmax (x.r - ||r||^2 / 2)
            score = X @ R.T - 0.5 * np.sum(R ** 2, axis=1)
            k = score.argmax(axis=1)
        else:
            k = S.argmax(axis=1)
        top2 = np.sort(S, axis=1)[:, -2:]
        rows.append(pd.DataFrame({
            "cluster_id": k,
            "similarity": S[np.arange(len(k)), k],
            "best_similarity": top2[:, 1],
            "second_similarity": top2[:, 0],
        }))
    out = pd.concat(rows, ignore_index=True)
    out["rule"] = rule
    return out


def soft_membership(embeddings: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Cosine similarity of each phrase to every centre (as in the report run)."""
    return l2(embeddings) @ l2(centroids).T


def sanity_check(true_cluster: np.ndarray, placed: pd.DataFrame) -> dict:
    """How often placement reproduces the report run's stored cluster ids."""
    t = np.asarray(true_cluster)
    p = placed["cluster_id"].to_numpy()
    agree = t == p
    by_cluster = pd.Series(agree).groupby(t).mean().sort_values()
    wrong = pd.DataFrame({"stored": t[~agree], "placed": p[~agree]})
    top_swaps = (wrong.value_counts().head(10).rename("n").reset_index()
                 if len(wrong) else pd.DataFrame(columns=["stored", "placed", "n"]))
    return {
        "n": int(len(t)),
        "agreement": float(agree.mean()),
        "rule": str(placed["rule"].iloc[0]),
        "worst_clusters": by_cluster.head(10),
        "top_swaps": top_swaps,
        "margin_when_wrong": float((placed.loc[~agree, "best_similarity"]
                                    - placed.loc[~agree, "second_similarity"]).median())
        if (~agree).any() else float("nan"),
    }


def far_threshold(report_similarity: np.ndarray, quantile: float = 0.05) -> float:
    """Similarity below which a phrase is "far" from the report themes.

    Set from the report phrases themselves: by default, the similarity that only
    the 5% least typical report phrases fall below.
    """
    return float(np.quantile(np.asarray(report_similarity), quantile))
