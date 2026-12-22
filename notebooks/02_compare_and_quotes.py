# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · Place interviews on the report pipeline, compare, pick quotes
#
# No API calls. Reads notebook 01's results and the paper's themes (dods stores,
# or a trial bundle), then:
#
# 1. checks placement reproduces the themes' own cluster assignments for the
#    report phrases;
# 2. places interview phrases on those frozen clusters;
# 3. compares cluster and lens shares with AI and non-AI reports;
# 4. adds interview pseudo-documents to the report distance map, using Neil's
#    own EMD/MDS/PERMANOVA code;
# 5. picks candidate quotes for each lens and cluster;
# 6. groups interview phrases far from every report theme.

# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dialogue_interviews import compare, dods, extract, place, quotes, themes
from dialogue_interviews.config import load_config

pd.set_option("display.max_colwidth", 80)
cfg = load_config()
RUN = cfg.run_dir
pipe = dods.load_pipeline(cfg.dods_repo, cfg.dods_index)
manifest = json.loads((RUN / "manifest.json").read_text())
if manifest["dods"]["settings_hash"] != pipe.settings_hash():
    raise RuntimeError("The report pipeline's extraction or embedding settings have changed since "
                       "notebook 01 ran (dods commit "
                       f"{manifest['dods']['commit'][:10]} → {pipe.commit[:10]}). "
                       "Re-run notebook 01 so interviews are extracted the same way as reports.")
stores = themes.load_themes(cfg.themes_source, pipe, cfg.themes_bundle)
if manifest["themes"]["fingerprint"] != stores.fingerprint:
    raise RuntimeError("The themes have changed since notebook 01 ran; re-run notebook 01.")
themes.ensure_report_embeddings(stores, pipe, RUN, embed=False)
TRIAL = "TRIAL · " if stores.trial else ""
OUT = RUN / f"compare__{stores.tag}"
OUT.mkdir(parents=True, exist_ok=True)
emd = pipe.import_emd()
chunks = pd.read_parquet(RUN / "chunks.parquet")
cache = extract.EmbeddingCache(RUN / "embeddings_cache")
print(f"Themes: {stores.source}{'  ← TRIAL' if stores.trial else ''} — {stores.description}")
print("Writing to", OUT)
for kind in dods.KINDS:
    s = stores[kind]
    print(f"{kind}: {len(s.phrases):,} report phrases, {s.n_clusters} clusters, "
          f"{len(s.lens_names)} lenses; {s.phrases['doc_id'].nunique()} reports")

# %% [markdown]
# ## 1. Sanity check: does placement reproduce the themes' clusters?
# Every report phrase is placed with k-means' own rule (nearest member mean).
# For dods stores agreement should be ~100%. For a bundle whose centres were
# rebuilt here it is close to 100% but not exact, because phrases were
# re-embedded and k-means boundaries are sensitive; well below ~95% means the
# bundle doesn't line up.

# %%
REPORT_SIM, SANITY = {}, {}
for kind in dods.KINDS:
    s = stores[kind]
    placed = place.assign(s.embeddings, s.centroids, s.centroids_raw)
    SANITY[kind] = place.sanity_check(s.phrases["cluster_id"], placed)
    REPORT_SIM[kind] = placed["similarity"].to_numpy()
    c = SANITY[kind]
    print(f"{kind:8s}: {c['agreement']:.2%} of {c['n']:,} report phrases placed in their own cluster")
    if c["agreement"] < 0.97:
        display(c["top_swaps"])

# %% [markdown]
# ## 2. Place interview phrases

# %%
P, EMB, FAR_T = {}, {}, {}
for kind in dods.KINDS:
    s = stores[kind]
    df = pd.read_parquet(RUN / f"interview_{kind}s.parquet")
    X = cache.get(df[kind].tolist())
    placed = place.assign(X, s.centroids, s.centroids_raw)
    df = pd.concat([df.reset_index(drop=True), placed], axis=1)
    df["pseudo_doc"] = df["chunk_id"].map(chunks.set_index("chunk_id")["pseudo_doc"])
    df["cluster_label"] = df["cluster_id"].map(s.labels)
    FAR_T[kind] = place.far_threshold(REPORT_SIM[kind], 0.05)
    df["far_from_reports"] = df["best_similarity"] < FAR_T[kind]
    P[kind], EMB[kind] = df, X
    df.to_parquet(OUT / f"placed_{kind}s.parquet", index=False)
    print(f"{kind:8s}: {len(df):,} phrases; median similarity to centre {df['similarity'].median():.3f} "
          f"(reports {np.median(REPORT_SIM[kind]):.3f}); "
          f"{df['far_from_reports'].mean():.1%} far from every report cluster (reports: 5% by construction)")

# %% [markdown]
# ## 3. Cluster and lens shares

# %%
TABLES = {}
for kind in dods.KINDS:
    s = stores[kind]
    ct = compare.cluster_comparison(P[kind]["cluster_id"], s.phrases, s.labels, s.n_clusters,
                                    s.cross_cutting, stores.ai_label)
    lt = compare.lens_comparison(ct, s.lens_weights, s.lens_names)
    ct.to_csv(OUT / f"cluster_comparison_{kind}.csv", index=False)
    lt.to_csv(OUT / f"lens_comparison_{kind}.csv", index=False)
    TABLES[kind] = (ct, lt)

fmt = {c: "{:.1%}" for c in ["interviews", "ai_reports", "nonai_pooled", "nonai_tech_weighted",
                              "vs_ai_reports", "vs_nonai_pooled"]}
TABLES["concern"][1].style.format(fmt).set_caption(f"{TRIAL}Concern lenses")

# %%
TABLES["benefit"][1].style.format(fmt).set_caption(f"{TRIAL}Benefit lenses")

# %% [markdown]
# Clusters most over- and under-represented in interviews relative to AI reports:

# %%
def extremes(ct, n=12):
    cols = ["cluster_id", "label", "interviews", "ai_reports", "nonai_pooled", "vs_ai_reports",
            "n_interview_phrases"] + (["cross_cutting"] if "cross_cutting" in ct else [])
    s = ct.sort_values("vs_ai_reports")
    return pd.concat([s.tail(n)[::-1], s.head(n)])[cols]

extremes(TABLES["concern"][0]).style.format(fmt).set_caption("Concern clusters: interviews vs AI reports")

# %%
extremes(TABLES["benefit"][0]).style.format(fmt).set_caption("Benefit clusters: interviews vs AI reports")

# %% [markdown]
# ### Shared repertoire (needs 05_shared saved)

# %%
cc = [compare.crosscut_share(P[k]["cluster_id"], stores[k].phrases, stores[k].cross_cutting,
                             stores.ai_label).assign(kind=k)
      for k in dods.KINDS if stores[k].cross_cutting is not None]
if cc:
    cc = pd.concat(cc, ignore_index=True)
    cc.to_csv(OUT / "crosscut_share.csv", index=False)
    display(cc)
else:
    print("No cross-cutting flags in these themes (dods: save 05_shared; bundle: cross_cutting_*.csv).")

# %% [markdown]
# ### Which interview questions feed which lenses

# %%
for kind in dods.KINDS:
    s = stores[kind]
    sp = compare.section_profile(P[kind], s.lens_weights, s.lens_names, s.n_clusters)
    sp.to_csv(OUT / f"section_lens_profile_{kind}.csv")
    display(sp.style.format("{:.0%}").background_gradient(axis=None).set_caption(f"{kind} lenses by question"))

# %% [markdown]
# ## 4. Distance map
# Interviews are pooled into pseudo-documents of `pseudo_doc_size` interviews.
# Reports keep their positions on the 06_distance map; pseudo-documents are
# projected onto it.

# %%
DIST = {}
for kind in dods.KINDS:
    res = compare.distance_analysis(emd, stores[kind], P[kind], cfg.min_phrases_per_doc,
                                    stores.ai_label, seed=cfg.sample_seed)
    DIST[kind] = res
    res["points"].to_csv(OUT / f"distance_map_{kind}.csv", index=False)
    res["summary"].to_csv(OUT / f"distance_summary_{kind}.csv", index=False)
    res["nearest_reports"].to_csv(OUT / f"nearest_reports_{kind}.csv", index=False)
    res["permanova"].to_csv(OUT / f"distance_permanova_{kind}.csv", index=False)
    chk = res["check_vs_saved"]
    n_int = res["points"]["group"].str.startswith("Interviews").sum()
    print(f"{kind}: {len(res['report_docs'])} reports, {n_int} interview pseudo-documents "
          f"({res['n_pseudo_docs_dropped']} dropped for < {cfg.min_phrases_per_doc} phrases)")
    if chk["available"]:
        print(f"   report EMD vs saved 06_distance: max diff {chk['max_abs_diff']:.2e}, r = {chk['correlation']:.6f}")
    else:
        print("   no saved report distances in these themes: computed here with Neil's EMD code")
    display(res["summary"].round(4))
    display(res["permanova"].round(4))

# %%
COLOURS = {"AI": "#2a78d6", "Non-AI": "#1baf7a"}
for c, col in zip(cfg.countries, ["#c0392b", "#8e44ad", "#d4a017", "#5d6d7e", "#16a085"]):
    COLOURS[f"Interviews {c}"] = col
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=130)
for ax, kind in zip(axes, dods.KINDS):
    pts = DIST[kind]["points"]
    for g, col in COLOURS.items():
        m = pts["group"] == g
        if m.any():
            inter = g.startswith("Interviews")
            ax.scatter(pts.loc[m, "mds_1"], pts.loc[m, "mds_2"], c=col, marker="D" if inter else "o",
                       s=30 if inter else 18 + pts.loc[m, "n_phrases"] / 12,
                       edgecolors="white", linewidths=0.8, alpha=0.85, label=f"{g} ({m.sum()})")
    ex = DIST[kind]["explained"]
    ax.set_xlabel(f"MDS axis 1 ({ex[0]:.0%})"); ax.set_ylabel(f"MDS axis 2 ({ex[1]:.0%})")
    ax.set_title(f"{TRIAL}{kind.title()}s: reports and interview pseudo-documents", loc="left", fontsize=10)
    ax.axhline(0, c="#ddd", lw=0.6, zorder=0); ax.axvline(0, c="#ddd", lw=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=8)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "figure_distance_map.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# Reports closest to the interviews on average (concerns):

# %%
DIST["concern"]["nearest_reports"].head(10)

# %% [markdown]
# ## 5. Candidate quotes
# For each lens, the clusters interviews use most, with the answers whose
# phrases sit closest to each cluster centre (one per interview). Candidates to
# read and choose from; interviews with content warnings are skipped by default.

# %%
for kind in dods.KINDS:
    s = stores[kind]
    lq = quotes.lens_quotes(P[kind], chunks, kind, s.labels, s.lens_weights, s.lens_names,
                            exclude_content_warnings=cfg.exclude_content_warnings)
    lq.to_csv(OUT / f"quotes_by_lens_{kind}.csv", index=False)
    (OUT / f"quotes_by_lens_{kind}.md").write_text(
        quotes.quotes_markdown(lq, kind, f"{TRIAL}Interview quotes by {kind} lens"))
    cq = quotes.cluster_quotes(P[kind], chunks, kind, s.labels, per_cluster=5,
                               exclude_content_warnings=cfg.exclude_content_warnings)
    cq.to_csv(OUT / f"quotes_by_cluster_{kind}.csv", index=False)
    print(f"{kind}: {len(lq)} lens quotes, {len(cq)} cluster quotes")

lq_c = pd.read_csv(OUT / "quotes_by_lens_concern.csv")
lq_c.groupby("lens").head(2)[["lens", "cluster_label", "concern", "section_label", "excerpt"]]

# %% [markdown]
# ## 6. What doesn't map: interview phrases far from every report cluster
# "Far" = best similarity to any report centre below the level only the 5% least
# typical report phrases fall below. Groups are a quick k-means, to read rather
# than report.

# %%
for kind in dods.KINDS:
    df = P[kind]
    groups, ex = quotes.far_phrase_groups(df, EMB[kind], FAR_T[kind], chunks, kind,
                                          exclude_content_warnings=cfg.exclude_content_warnings)
    groups.to_csv(OUT / f"far_groups_{kind}.csv", index=False)
    ex.to_csv(OUT / f"far_examples_{kind}.csv", index=False)
    print(f"\n{kind}: {df['far_from_reports'].sum():,} far phrases ({df['far_from_reports'].mean():.1%}) "
          f"in {len(groups)} groups")
    display(groups)

# %%
(OUT / "stamp.json").write_text(json.dumps({
    "trial": stores.trial, "themes_source": stores.source, "dods_commit": pipe.commit,
    "themes_fingerprint": stores.fingerprint,
    "interview_counts": manifest["counts"],
    "placement_agreement": {k: v["agreement"] for k, v in SANITY.items()},
    "far_thresholds": FAR_T}, indent=2))
print("Saved to", OUT)
