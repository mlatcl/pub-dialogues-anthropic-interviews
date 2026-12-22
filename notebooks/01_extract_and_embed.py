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
# # 01 · Interview chunks → phrases → embeddings
#
# Extracts concern and benefit phrases from the interviews **exactly as the
# dods-pub-dialogue pipeline extracts them from reports**. It calls the same
# vongole function with the arguments Neil's `02_extract` stage declares, then
# embeds with his `02_embed` settings. Nothing about the report pipeline is set
# in this repo.
#
# It also prepares the **paper's themes** that notebook 02 places interviews on:
# from the dods stores, or, for trialling, from a bundle exported from any run
# (`themes:` in `config.yml`). A bundle's report phrases are embedded here once,
# so its cluster centres are in the same space as the interview phrases.
#
# This is the only notebook besides 03 that calls the API. Every step caches to
# `results/<run_name>/` and resumes. Your API key is read from the environment,
# a gitignored `.env`, or a hidden `getpass` prompt, never from code.

# %%
import json
import time
from datetime import datetime, timezone

import pandas as pd

from dialogue_interviews import access, dods, extract, themes
from dialogue_interviews.config import load_config
from dialogue_interviews.secrets import ensure_api_key

cfg = load_config()
RUN = cfg.run_dir
RUN.mkdir(parents=True, exist_ok=True)
print("Results folder:", RUN)

# %% [markdown]
# ## 1. The report pipeline's extraction settings
# Read from the dods-pub-dialogue checkout. Check these look right before
# spending anything.

# %%
pipe = dods.load_pipeline(cfg.dods_repo, cfg.dods_index)
settings = pipe.settings_summary()
print(f"dods-pub-dialogue at {pipe.root} (commit {pipe.commit[:10]})")
for kind, kw in settings["extract"].items():
    shown = {k: (v[:60] + "…" if isinstance(v, str) and len(v) > 60 else v)
             for k, v in kw.items() if k != "tech_words"}
    print(f"  {kind}: {shown}")
print(f"  temperature: {'not passed by the stage → vongole default' if 'temperature' not in settings['extract']['concern'] else settings['extract']['concern']['temperature']}")
print(f"  vongole truncates input at {dods.VONGOLE_TEXT_CAP:,} characters; interview sections are split to fit")
print(f"  embedding: {pipe.embedding_model}, L2-normalised: {pipe.l2_normalise}")
print(f"  pipeline tech-word filter applied to interviews: {cfg.apply_dods_tech_filter} "
      f"(product names always filtered)")

# %% [markdown]
# ## 2. The paper's themes

# %%
TH = themes.load_themes(cfg.themes_source, pipe, cfg.themes_bundle)
print(f"Themes: {TH.source}{'  ← TRIAL: results will be marked as such' if TH.trial else ''}")
print(f"  {TH.description}")
for kind in dods.KINDS:
    t = TH[kind]
    print(f"  {kind}: {len(t.phrases):,} report phrases, {t.n_clusters} clusters, {len(t.lens_names)} lenses; "
          f"centroids {'stored' if t.centroids is not None else 'to be rebuilt from embeddings'}")

# %% [markdown]
# ## 3. Interviews → question-section chunks (no API)

# %%
t0 = time.time()
interviews = access.load_interviews(cfg.transcripts_path, cfg.countries, cfg.languages)
print(f"Loaded {len(interviews):,} interviews in {time.time() - t0:.0f}s:",
      interviews["country"].value_counts().to_dict())
interviews = access.sample_interviews(interviews, cfg.sample_per_country, cfg.sample_seed)
interviews[["id", "country", "language"]].to_csv(RUN / "interview_sample.csv", index=False)
print("After sampling:", interviews["country"].value_counts().to_dict())

chunks, coverage = access.build_chunks(interviews, cfg.sections, cfg.min_answer_words,
                                       max_chars=dods.VONGOLE_TEXT_CAP)
chunks["pseudo_doc"] = chunks["interview_id"].map(
    access.assign_pseudo_documents(interviews["id"], interviews["country"],
                                   cfg.pseudo_doc_size, cfg.sample_seed))
chunks.to_parquet(RUN / "chunks.parquet", index=False)
coverage.to_csv(RUN / "section_coverage.csv", index=False)

print(f"\n{len(chunks):,} chunks from {chunks['interview_id'].nunique():,} interviews")
print(f"All nine sections found in {(coverage['n_sections'] == 9).mean():.1%} of interviews")
print(coverage[access.SECTION_KEYS].mean().map("{:.1%}".format).to_string())
chunks.groupby("section_label")["answer_words"].describe()[["count", "50%", "max"]]

# %% [markdown]
# Spot-check a few chunks before paying for extraction:

# %%
for r in chunks.sample(3, random_state=1).itertuples():
    print(f"--- {r.chunk_id}\n{r.text[:600]}\n")

# %% [markdown]
# ## 4. Cost estimate

# %%
n_calls = 2 * len(chunks)
in_tokens = 2 * (chunks["text"].str.len().sum() / 4 + len(chunks) * 450)
print(f"Extraction: {n_calls:,} calls, ~{in_tokens / 1e6:.1f}M input tokens, "
      f"~{n_calls / cfg.calls_per_minute:.0f} minutes at {cfg.calls_per_minute}/min")
if all(TH[k].embeddings is None for k in dods.KINDS):
    n_rep = sum(len(TH[k].phrases) for k in dods.KINDS)
    print(f"Themes bundle: {n_rep:,} report phrases to embed once (~{n_rep * 8 / 1e6:.1f}M tokens)")
print("Check current prices before a full run.")

# %% [markdown]
# ## 5. API key
# Prints only where the key came from, never the key.

# %%
print("API key from:", ensure_api_key("OPENAI_API_KEY"))

# %% [markdown]
# ## 6. Extract concern and benefit phrases (vongole, report pipeline settings)

# %%
limiter = extract.RateLimiter(cfg.calls_per_minute)
complete = extract.make_complete(limiter)

records, phrase_tables, yields = {}, {}, []
for kind in dods.KINDS:
    records[kind] = extract.run_extraction(chunks, kind, RUN / f"extraction_{kind}.jsonl", pipe,
                                           complete, cfg.max_workers, cfg.apply_dods_tech_filter)
    errs = sum(1 for c in chunks["chunk_id"] if records[kind].get(c, {}).get("error"))
    print(f"{kind}: {errs} chunk(s) failed — re-run this cell to retry them" if errs else f"{kind}: done")
    phrase_tables[kind] = extract.phrases_table(records[kind], chunks, kind)
    yields.append(extract.yield_summary(records[kind], chunks, kind))

yield_table = pd.concat(yields, ignore_index=True)
yield_table.to_csv(RUN / "extraction_yield.csv", index=False)
yield_table

# %% [markdown]
# ## 7. Embed interview phrases (report pipeline's embedding settings)

# %%
cache = extract.EmbeddingCache(RUN / "embeddings_cache")
for kind in dods.KINDS:
    df = phrase_tables[kind]
    extract.embed_texts(df[kind].tolist(), cache, pipe, cfg.embedding_batch_size, limiter)
    df.to_parquet(RUN / f"interview_{kind}s.parquet", index=False)
    print(f"{kind}: {len(df):,} phrases embedded")

# %% [markdown]
# ## 8. Embed the themes' report phrases (bundles only; once, cached)
# dods stores already hold these embeddings. For a bundle they are needed to
# rebuild centres (if it has none) and for the placement sanity check.

# %%
themes.ensure_report_embeddings(TH, pipe, RUN, embed=True, batch_size=cfg.embedding_batch_size,
                                limiter=limiter)
print("Report phrase embeddings ready:", {k: TH[k].embeddings.shape for k in dods.KINDS})

# %% [markdown]
# ## 9. Manifest
# Records the dods-pub-dialogue commit, a hash of the extraction settings and
# the themes used. Notebook 02 refuses to compare if either has changed since.

# %%
manifest = {
    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "dataset": {"source": access.DATASET_URL, "citation": access.DATASET_CITATION},
    "dods": {"repo": str(pipe.root), "commit": pipe.commit, "index": pipe.index,
             "settings_hash": pipe.settings_hash(),
             "embedding_model": pipe.embedding_model, "l2_normalise": pipe.l2_normalise},
    "themes": {"source": TH.source, "trial": TH.trial, "fingerprint": TH.fingerprint},
    "interview_settings": {k: v for k, v in cfg.raw.items()},
    "counts": {"interviews": int(chunks["interview_id"].nunique()), "chunks": int(len(chunks)),
               **{f"{k}_phrases": int(len(v)) for k, v in phrase_tables.items()}},
}
(RUN / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
print(json.dumps(manifest["counts"], indent=2))
