"""Compare interview phrases with the report corpus on the report pipeline's terms.

1. **Cluster and lens shares**: interviews against AI reports, non-AI reports
   pooled, and the technology-weighted non-AI baseline.
2. **Shared repertoire**: share of interview phrases in the cross-cutting
   clusters (from 05_shared, when saved).
3. **Distance map**: EMD between interview pseudo-documents and every report,
   using Neil's own ``analysis.emd``. Interviews are projected onto the report
   MDS map without moving it.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def shares(cluster_ids: Sequence[int], n_clusters: int) -> np.ndarray:
    counts = np.bincount(np.asarray(cluster_ids, dtype=int), minlength=n_clusters).astype(float)
    return counts / counts.sum() if counts.sum() else counts


def report_baselines(report_phrases: pd.DataFrame, n_clusters: int, ai_label: str = "AI") -> pd.DataFrame:
    """Cluster shares for AI reports and the two non-AI baselines."""
    rp = report_phrases
    is_ai = rp["technology"] == ai_label
    non_ai = rp[~is_ai]
    per_tech = np.vstack([shares(g["cluster_id"], n_clusters) for _, g in non_ai.groupby("technology")])
    return pd.DataFrame({
        "cluster_id": np.arange(n_clusters),
        "ai_reports": shares(rp.loc[is_ai, "cluster_id"], n_clusters),
        "nonai_pooled": shares(non_ai["cluster_id"], n_clusters),
        "nonai_tech_weighted": per_tech.mean(axis=0),
    })


def cluster_comparison(interview_clusters: Sequence[int], report_phrases: pd.DataFrame,
                       labels: Dict[int, str], n_clusters: int,
                       cross_cutting: Optional[np.ndarray] = None, ai_label: str = "AI") -> pd.DataFrame:
    """One row per report cluster: interview share vs report baselines."""
    t = report_baselines(report_phrases, n_clusters, ai_label)
    t.insert(1, "label", t["cluster_id"].map(labels))
    t.insert(2, "interviews", shares(interview_clusters, n_clusters))
    t["n_interview_phrases"] = np.bincount(np.asarray(interview_clusters, int), minlength=n_clusters)
    t["vs_ai_reports"] = t["interviews"] - t["ai_reports"]
    t["vs_nonai_pooled"] = t["interviews"] - t["nonai_pooled"]
    t["ratio_vs_ai_reports"] = t["interviews"] / t["ai_reports"].replace(0, np.nan)
    if cross_cutting is not None:
        t["cross_cutting"] = np.asarray(cross_cutting, bool)
    return t


def lens_comparison(cluster_table: pd.DataFrame, lens_weights: np.ndarray,
                    lens_names: Sequence[str]) -> pd.DataFrame:
    """Lens prominence = cluster shares weighted by the pipeline's soft lens weights."""
    cols = ["interviews", "ai_reports", "nonai_pooled", "nonai_tech_weighted"]
    S = cluster_table.sort_values("cluster_id")[cols].to_numpy()
    out = pd.DataFrame((S.T @ lens_weights).T, columns=cols)
    out.insert(0, "lens", list(lens_names))
    out["vs_ai_reports"] = out["interviews"] - out["ai_reports"]
    out["vs_nonai_pooled"] = out["interviews"] - out["nonai_pooled"]
    return out.sort_values("interviews", ascending=False).reset_index(drop=True)


def crosscut_share(interview_clusters: Sequence[int], report_phrases: pd.DataFrame,
                   cross_cutting: np.ndarray, ai_label: str = "AI") -> pd.DataFrame:
    """Share of phrases in the cross-cutting clusters, interviews vs reports."""
    cc = set(np.flatnonzero(np.asarray(cross_cutting, bool)))
    rp = report_phrases
    is_ai = rp["technology"] == ai_label
    return pd.DataFrame({
        "corpus": ["interviews", "AI reports", "non-AI reports"],
        "share_in_cross_cutting": [pd.Series(interview_clusters).isin(cc).mean(),
                                   rp.loc[is_ai, "cluster_id"].isin(cc).mean(),
                                   rp.loc[~is_ai, "cluster_id"].isin(cc).mean()],
        "n_cross_cutting_clusters": len(cc),
    })


def section_profile(interview_phrases: pd.DataFrame, lens_weights: np.ndarray,
                    lens_names: Sequence[str], n_clusters: int) -> pd.DataFrame:
    """Lens shares by interview question."""
    rows = {sec: shares(g["cluster_id"], n_clusters) @ lens_weights
            for sec, g in interview_phrases.groupby("section")}
    return pd.DataFrame(rows, index=list(lens_names)).T


# ---------------------------------------------------------------------------
# Distance map
# ---------------------------------------------------------------------------

def report_counts(report_phrases: pd.DataFrame, n_clusters: int):
    """Document x cluster counts in the same document order as 06_distance (sorted ids)."""
    docs = sorted(report_phrases["doc_id"].astype(str).unique())
    idx = {d: i for i, d in enumerate(docs)}
    C = np.zeros((len(docs), n_clusters))
    for d, k in zip(report_phrases["doc_id"].astype(str), report_phrases["cluster_id"]):
        if 0 <= int(k) < n_clusters:
            C[idx[d], int(k)] += 1
    tech = report_phrases.drop_duplicates("doc_id").set_index(
        report_phrases.drop_duplicates("doc_id")["doc_id"].astype(str))["technology"]
    return C, docs, [str(tech[d]) for d in docs]


def interview_group(pseudo_doc: str) -> str:
    """'interviews_GB_003' -> 'Interviews GB'."""
    parts = str(pseudo_doc).split("_")
    return f"Interviews {parts[1]}" if len(parts) >= 3 else "Interviews"


def project_mds(emd, D_ref: np.ndarray, d_new: np.ndarray, n_components: int = 2) -> dict:
    """Neil's classical MDS of ``D_ref`` plus Gower's out-of-sample projection.

    ``d_new`` is (m, n): distances from each new point to the n reference
    points. Reference coordinates are exactly those of the report map; new
    points are added without moving it.
    """
    mds = emd.classical_mds(D_ref, n_components=n_components)
    X = np.asarray(mds["coords"], dtype=float)
    lam = np.asarray(mds["eigenvalues"], dtype=float)
    a = (D_ref ** 2).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Y = 0.5 * ((a[None, :] - d_new ** 2) @ X) / np.where(lam > 0, lam, np.nan)[None, :]
    return {"ref_coords": X, "new_coords": np.nan_to_num(Y), "explained": mds["variance_explained"]}


def distance_analysis(emd, store, interview_phrases: pd.DataFrame, min_interview_phrases: int = 50,
                      ai_label: str = "AI", n_perm: int = 9999, seed: int = 42,
                      max_workers: int = 4) -> dict:
    """EMD between report documents and interview pseudo-documents.

    ``emd`` is Neil's ``analysis.emd`` module; ``store`` a ``dods.KindStore``.
    Reports are those with at least one phrase of this kind (as in 06_distance).
    Interview pseudo-documents need ``min_interview_phrases`` phrases.
    """
    K = store.n_clusters
    C_r, docs_r, tech_r = report_counts(store.phrases, K)
    active = C_r.sum(axis=1) > 0
    C_r, docs_r = C_r[active], [d for d, a in zip(docs_r, active) if a]
    tech_r = [t for t, a in zip(tech_r, active) if a]

    ip = interview_phrases
    pdocs = sorted(ip["pseudo_doc"].dropna().unique())
    C_i = np.vstack([np.bincount(ip.loc[ip["pseudo_doc"] == d, "cluster_id"].astype(int), minlength=K)
                     for d in pdocs]) if pdocs else np.zeros((0, K))
    keep = C_i.sum(axis=1) >= min_interview_phrases
    C_i, pdocs = C_i[keep], [d for d, k in zip(pdocs, keep) if k]

    cost = emd.cosine_ground_cost(store.centroids)
    D = emd.emd_distance_matrix(np.vstack([C_r, C_i]), cost, max_workers=max_workers)
    nr = len(docs_r)
    D_rr, D_ir = D[:nr, :nr], D[nr:, :nr]

    # Check against the saved 06_distance matrix (same documents, same order)
    check = {"available": False}
    if store.emd_matrix is not None and store.roster is not None:
        saved_docs = [str(d) for d in store.roster["doc_id"]]
        pos = {d: i for i, d in enumerate(saved_docs)}
        if all(d in pos for d in docs_r):
            ix = [pos[d] for d in docs_r]
            S = np.asarray(store.emd_matrix)[np.ix_(ix, ix)]
            iu = np.triu_indices_from(S, 1)
            check = {"available": True, "max_abs_diff": float(np.abs(S[iu] - D_rr[iu]).max()),
                     "correlation": float(np.corrcoef(S[iu], D_rr[iu])[0, 1]) if len(iu[0]) > 1 else 1.0}

    proj = project_mds(emd, D_rr, D_ir)
    int_groups = [interview_group(d) for d in pdocs]
    rep_groups = ["AI" if t == ai_label else "Non-AI" for t in tech_r]
    groups = np.array(rep_groups + int_groups)
    coords = np.vstack([proj["ref_coords"], proj["new_coords"]]) if len(pdocs) else proj["ref_coords"]
    points = pd.DataFrame({"doc": docs_r + pdocs, "group": groups,
                           "technology": tech_r + int_groups,
                           "n_phrases": np.concatenate([C_r.sum(1), C_i.sum(1)]).astype(int),
                           "mds_1": coords[:, 0], "mds_2": coords[:, 1]})

    def mean_within(m):
        sub = D[np.ix_(m, m)]
        return float(sub[np.triu_indices_from(sub, 1)].mean()) if m.sum() > 1 else np.nan

    summary = []
    for ig in sorted(set(int_groups)):
        mi = groups == ig
        for g in sorted(set(groups)):
            m = groups == g
            summary.append({"from": ig, "to": g, "n_docs_to": int(m.sum()),
                            "mean_emd": mean_within(mi) if g == ig else float(D[np.ix_(mi, m)].mean())})
    for g in ("AI", "Non-AI"):
        m = groups == g
        summary.append({"from": g, "to": g, "n_docs_to": int(m.sum()), "mean_emd": mean_within(m)})

    nearest = (pd.DataFrame(D_ir, index=int_groups, columns=docs_r).groupby(level=0).mean().T
               .rename_axis("report").reset_index())
    nearest.insert(1, "technology", tech_r)
    if nearest.shape[1] > 2:
        nearest = nearest.sort_values(nearest.columns[2]).reset_index(drop=True)

    tests = []
    pairs = [("AI", "Non-AI")] + [(ig, g) for ig in sorted(set(int_groups)) for g in ("AI", "Non-AI")]
    for a, b in pairs:
        m = np.isin(groups, [a, b])
        if (groups == a).sum() >= 2 and (groups == b).sum() >= 2:
            r = emd.permanova(D[np.ix_(m, m)], groups[m], n_permutations=n_perm, seed=seed)
            tests.append({"comparison": f"{a} vs {b}", "n": r["n"], "R2": r["r2"],
                          "pseudo_F": r["pseudo_f"], "p_value": r["pvalue"]})

    return {"D": D, "points": points, "explained": proj["explained"],
            "summary": pd.DataFrame(summary), "nearest_reports": nearest,
            "permanova": pd.DataFrame(tests), "check_vs_saved": check,
            "report_docs": docs_r, "n_pseudo_docs_dropped": int((~keep).sum())}
