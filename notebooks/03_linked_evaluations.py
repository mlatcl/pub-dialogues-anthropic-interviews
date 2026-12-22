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
# # 03 · Linked evaluations: how people connect benefits and concerns
#
# The report pipeline treats concerns and benefits as separate phrases. This
# notebook extracts places where a participant **explicitly links** a benefit to
# a concern (for example, "faster development, but I no longer understand my own
# codebase"). It also records any response they describe: a boundary, a
# checking habit or a change in practice. Both halves of each link are placed on
# the report pipeline's frozen clusters, giving a benefit-lens × concern-lens matrix.
#
# Run after notebooks 01 and 02, on the same interview sample. Calls the API in
# sections 2 and 3 (and 7 if the report contrast is switched on).
#
# **Read before interpreting:**
# * The guide asks for a good and a bad story, so co-occurrence is designed in.
#   The matrix is compared with a **co-mention baseline** (pairs that merely
#   appear in the same interview, from notebook 02) and with **independence**.
# * Every link quotes the participant. Quotes are checked against the
#   transcript, and links with evidence that isn't found are dropped.
# * Nothing here is reportable until the **validation sheet** (section 6) has
#   been hand-coded and scored.

# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dialogue_interviews import access, dods, extract, linked, place, themes
from dialogue_interviews.config import load_config
from dialogue_interviews.secrets import ensure_api_key, key_var_for

pd.set_option("display.max_colwidth", 120)
cfg = load_config()
RUN = cfg.run_dir

pipe = dods.load_pipeline(cfg.dods_repo, cfg.dods_index)
manifest = json.loads((RUN / "manifest.json").read_text())
if manifest["dods"]["settings_hash"] != pipe.settings_hash():
    raise RuntimeError("The report pipeline's settings changed since notebook 01 ran; re-run 01 and 02.")
stores = themes.load_themes(cfg.themes_source, pipe, cfg.themes_bundle)
if manifest["themes"]["fingerprint"] != stores.fingerprint:
    raise RuntimeError("The themes have changed since notebook 01 ran; re-run notebook 01.")
themes.ensure_report_embeddings(stores, pipe, RUN, embed=False)
TRIAL = "TRIAL · " if stores.trial else ""
OUT = RUN / f"linked__{stores.tag}"
OUT.mkdir(parents=True, exist_ok=True)
print(f"Themes: {stores.source}{'  ← TRIAL' if stores.trial else ''}; writing to {OUT}")
TECH = extract.PRODUCT_WORDS + (pipe.tech_words if cfg.apply_dods_tech_filter else [])

# %% [markdown]
# ## 1. Interview texts (same sample as notebook 01)

# %%
sample_ids = pd.read_csv(RUN / "interview_sample.csv")["id"]
interviews = access.load_interviews(cfg.transcripts_path, cfg.countries, cfg.languages)
interviews = interviews[interviews["id"].isin(set(sample_ids))].reset_index(drop=True)

rows = []
for r in interviews.itertuples(index=False):
    text, participant, truncated = linked.interview_text(r.turns, cfg.linked_max_chars)
    cw = [] if r.content_warnings is None else list(r.content_warnings)
    rows.append({"item_id": r.id, "country": r.country, "text": text, "source_text": participant,
                 "truncated": truncated, "participant_words": len(participant.split()),
                 "content_warnings": "|".join(cw)})
items = pd.DataFrame(rows)
items = items[items["participant_words"] >= 20].reset_index(drop=True)
print(f"{len(items):,} interviews; {items['truncated'].sum()} truncated at {cfg.linked_max_chars:,} characters; "
      f"median {items['participant_words'].median():.0f} participant words")
print(f"Estimated cost: {len(items):,} calls, ~{(items['text'].str.len().sum() / 4 + len(items) * 700) / 1e6:.1f}M input tokens")

# %% [markdown]
# ## 2. Extract linked evaluations (API)

# %%
print("API key from:", ensure_api_key(key_var_for(cfg.linked_model)))
model_tag = cfg.linked_model.replace("/", "_")
complete = linked.make_json_completer(cfg.linked_model, cfg.linked_temperature,
                                      limiter=extract.RateLimiter(cfg.calls_per_minute))
# Link extraction doesn't depend on the themes, so its cache sits in the run folder
records = linked.run_links(items, RUN / f"links_{model_tag}.jsonl", complete, cfg.max_workers)
errors = sum(1 for i in items["item_id"] if records.get(i, {}).get("error"))
print(f"{errors} interview(s) failed — re-run this cell to retry" if errors else "done")

links_all = linked.links_table(records, items, TECH)
print(f"\n{len(links_all):,} links from {links_all['item_id'].nunique():,} of {len(items):,} interviews")
print("Evidence check:", links_all["evidence_status"].value_counts().to_dict())
print("Phrases still containing technology words:", int(links_all["tech_word"].sum()))

# %% [markdown]
# Keep links whose evidence is verified (or partly verified) and whose phrases
# are free of product names (and pipeline tech words, if that filter is on).

# %%
links = links_all[(links_all["evidence_status"] != "failed") & (~links_all["tech_word"])].reset_index(drop=True)
per_interview = links.groupby("item_id").size().reindex(items["item_id"]).fillna(0)
print(f"Kept {len(links):,} links. Interviews with ≥1 link: {(per_interview > 0).mean():.0%}; "
      f"mean {per_interview.mean():.2f} links per interview")
display(links["link_type"].value_counts().rename("links").to_frame()
        .join(pd.Series(linked.LINK_TYPES, name="meaning")))
display(pd.crosstab(links["basis"], links["response_type"], margins=True))

# %% [markdown]
# ## 3. Place both halves on the report pipeline's clusters (API: embeddings only)

# %%
cache = extract.EmbeddingCache(RUN / "embeddings_cache")
for kind in dods.KINDS:
    s = stores[kind]
    X = extract.embed_texts(links[kind].tolist(), cache, pipe, cfg.embedding_batch_size)
    p = place.assign(X, s.centroids, s.centroids_raw)
    links[f"{kind}_cluster"] = p["cluster_id"].to_numpy()
    links[f"{kind}_similarity"] = p["similarity"].to_numpy()
    links[f"{kind}_label"] = links[f"{kind}_cluster"].map(s.labels)
links.to_csv(OUT / "links.csv", index=False)
links[["benefit", "benefit_label", "concern", "concern_label", "link_type"]].head(10)

# %% [markdown]
# ## 4. Benefit-lens × concern-lens matrix
#
# Each link adds its benefit cluster's lens weights × its concern cluster's lens
# weights (the run's soft membership). **Lift vs independence** > 1: this pair is
# linked more often than the two lenses' overall frequencies predict.
# **Lift vs co-mention** > 1: people link this pair more than it simply turns up
# together in the same interviews.

# %%
Wb, Wc = stores.benefit.lens_weights, stores.concern.lens_weights
BL, CL = stores.benefit.lens_names, stores.concern.lens_names
observed = linked.lens_matrix(links["benefit_cluster"], links["concern_cluster"], Wb, Wc)

comention = None
pb = RUN / f"compare__{stores.tag}" / "placed_benefits.parquet"
pc = RUN / f"compare__{stores.tag}" / "placed_concerns.parquet"
if pb.exists() and pc.exists():
    comention = linked.comention_matrix(pd.read_parquet(pb), pd.read_parquet(pc), Wb, Wc,
                                        interviews=items["item_id"])
else:
    print("Run notebook 02 first for the co-mention baseline; showing independence only.")

tables = linked.lift_tables(observed, comention, BL, CL)
boot = linked.bootstrap_lift(links, Wb, Wc, n_boot=cfg.n_bootstrap, seed=cfg.sample_seed)
for name, t in tables.items():
    t.to_csv(OUT / f"matrix_{name}.csv")
pd.DataFrame(observed, index=BL, columns=CL).to_csv(OUT / "matrix_weighted_counts.csv")

cells = linked.top_cells(tables, links, Wb, Wc, boot, n=15)
if cells.empty:
    print("No lens pair has 5+ weighted links yet; use a larger sample (sample_per_country).")
cells.to_csv(OUT / "top_cells.csv", index=False)
cells.round(3)

# %%
def heat(ax, df, title, fmt="{:.2f}", center=None, cmap="Blues"):
    v = df.to_numpy(dtype=float)
    if center is not None:
        lim = np.nanmax(np.abs(np.log2(np.where(v > 0, v, np.nan))))
        im = ax.imshow(np.log2(np.where(v > 0, v, np.nan)), cmap="RdBu_r", vmin=-lim, vmax=lim)
    else:
        im = ax.imshow(v, cmap=cmap)
    ax.set_xticks(range(df.shape[1]), df.columns, rotation=50, ha="right", fontsize=7)
    ax.set_yticks(range(df.shape[0]), df.index, fontsize=7)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=5.5)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("Concern lens", fontsize=8); ax.set_ylabel("Benefit lens", fontsize=8)

n_panels = 3 if "lift_vs_comention" in tables else 2
fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6.5), dpi=130)
heat(axes[0], tables["share"] * 100, f"{TRIAL}Share of linked evaluations (%)", "{:.1f}")
heat(axes[1], tables["lift_vs_independence"], "Lift vs independence (log scale colour)", center=1)
if n_panels == 3:
    heat(axes[2], tables["lift_vs_comention"], "Lift vs co-mention baseline", center=1)
plt.tight_layout()
plt.savefig(OUT / "figure_linked_matrix.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Examples for the busiest cells
# The links that sit most squarely in each cell (one per interview), for reading.

# %%
lines = [f"# {TRIAL}Linked evaluations: examples by lens pair", "",
         "Participants' own words from the Anthropic 'Your thoughts on AI' release (CC BY 4.0). "
         "Cite by interview ID only. Candidates for reading, not findings.", ""]
ex_rows = []
for r in cells.head(8).itertuples():
    bi, ci = BL.index(r.benefit_lens), CL.index(r.concern_lens)
    ex = linked.cell_examples(links, Wb, Wc, bi, ci, n=4,
                              exclude_content_warnings=cfg.exclude_content_warnings)
    ex.insert(0, "cell", f"{r.benefit_lens} × {r.concern_lens}")
    ex_rows.append(ex)
    lines += [f"## {r.benefit_lens} × {r.concern_lens}",
              f"_{r.weighted_links:.0f} weighted links; lift vs independence {r.lift_vs_independence:.2f}_", ""]
    for e in ex.itertuples():
        lines += [f"- **{e.benefit}** ↔ **{e.concern}** ({e.link_type}, {e.basis}; {e.item_id})",
                  f"  {e.relationship}"]
        if isinstance(e.response, str) and e.response.strip():
            lines.append(f"  Response: {e.response}")
        lines += [f"  > {e.evidence}", ""]
pd.concat(ex_rows, ignore_index=True).to_csv(OUT / "cell_examples.csv", index=False)
(OUT / "cell_examples.md").write_text("\n".join(lines))
print("\n".join(lines[:40]))

# %% [markdown]
# ### Responses: how people handle the tension
# "Everyday governance": the rules, boundaries and checking habits people
# describe, by the concern lens they respond to.

# %%
resp = links[links["response_type"] != "none"].copy()
resp_by_lens = pd.DataFrame(
    {rt: (Wc[g["concern_cluster"].to_numpy(int)].sum(axis=0) if len(g) else np.zeros(len(CL)))
     for rt, g in resp.groupby("response_type")}, index=CL)
resp_by_lens.to_csv(OUT / "responses_by_concern_lens.csv")
print(f"{len(resp):,} links ({len(resp) / max(len(links), 1):.0%}) describe a response")
display(resp_by_lens.round(1))
resp[["item_id", "concern", "response_type", "response", "evidence"]].head(10)

# %% [markdown]
# ## 6. Validation sheet (hand-coding)
#
# Open `validation_sheet.xlsx`. In **interviews**, read each participant's
# answers *first* and note links the model missed. Then judge each extracted
# link in **links**. Save the file as `validation_sheet_coded.xlsx`, and the
# next cell reports precision and recall. Ideally two people code an overlap
# for agreement.

# %%
v_links, v_interviews = linked.validation_sheet(items, links_all, n=cfg.validation_sample,
                                                seed=cfg.sample_seed)
with pd.ExcelWriter(OUT / "validation_sheet.xlsx") as xw:
    v_interviews.to_excel(xw, sheet_name="interviews", index=False)
    v_links.to_excel(xw, sheet_name="links", index=False)
print(f"Wrote {len(v_interviews)} interviews and {len(v_links)} links to {OUT / 'validation_sheet.xlsx'}")

coded = OUT / "validation_sheet_coded.xlsx"
if coded.exists():
    score = linked.score_validation(pd.read_excel(coded, sheet_name="links"),
                                    pd.read_excel(coded, sheet_name="interviews"))
    print(json.dumps(score, indent=2, default=float))
else:
    print("No coded sheet yet.")

# %% [markdown]
# ## 7. Optional contrast: do the dialogue reports record links?
#
# Set `linked_report_chunks` > 0 to run the same task (worded for synthesis
# paragraphs) on a random sample of the pipeline's report chunks (`chunks.yml`). If reports rarely record
# links, that supports the paper's point that the concern/benefit framing, and
# synthesis reporting, flattens how people reason.

# %%
if cfg.linked_report_chunks > 0:
    import yaml
    rows = yaml.safe_load((pipe.corpus / "chunks.yml").read_text())
    chunks_r = pd.DataFrame(rows)
    chunks_r = chunks_r.sample(n=min(cfg.linked_report_chunks, len(chunks_r)), random_state=cfg.sample_seed)
    rep_items = pd.DataFrame({"item_id": chunks_r["unit_id"].astype(str),
                              "technology": chunks_r["technology"].astype(str),
                              "source_text": chunks_r["text"].astype(str),
                              "text": chunks_r["text"].astype(str).str[:dods.VONGOLE_TEXT_CAP]})
    rep_records = linked.run_links(rep_items, RUN / f"report_links_{model_tag}.jsonl", complete,
                                   cfg.max_workers, prompt=linked.LINKED_PROMPT_REPORT)
    rep_links = linked.links_table(rep_records, rep_items, TECH)
    rep_links = rep_links[rep_links["evidence_status"] != "failed"] if len(rep_links) else rep_links
    rep_links.to_csv(OUT / "report_links.csv", index=False)
    words_r = rep_items["source_text"].str.split().map(len).sum()
    words_i = items["participant_words"].sum()
    contrast = pd.DataFrame({
        "corpus": ["interviews", "report paragraphs"],
        "units": [len(items), len(rep_items)],
        "links": [len(links), len(rep_links)],
        "links_per_1000_words": [1000 * len(links) / words_i, 1000 * len(rep_links) / max(words_r, 1)],
        "share_with_response": [(links["response_type"] != "none").mean(),
                                (rep_links["response_type"] != "none").mean() if len(rep_links) else np.nan],
    })
    contrast.to_csv(OUT / "report_contrast.csv", index=False)
    display(contrast)
    if len(rep_links):
        display(pd.crosstab(rep_links["technology"], rep_links["link_type"]))
else:
    print("Report contrast off (linked_report_chunks: 0).")

# %%
with open(OUT / "stamp.json", "w") as f:
    json.dump({"trial": stores.trial, "themes_source": stores.source, "dods_commit": pipe.commit,
               "themes_fingerprint": stores.fingerprint,
               "linked_model": cfg.linked_model,
               "linked_temperature": cfg.linked_temperature, "interviews": int(len(items)),
               "links_extracted": int(len(links_all)), "links_kept": int(len(links)),
               "note": "Exploratory until hand-validated."},
              f, indent=2)
print("Saved to", OUT)
