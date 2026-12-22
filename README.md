# dialogue-interviews

Analyses Anthropic's **"Your thoughts on AI"** interviews with Claude users on
the terms of the [dods-pub-dialogue](https://github.com/mlatcl/dods-pub-dialogue)
report pipeline, for an addendum to the dialogue-analyser paper.

It does three things:

1. **Mapping.** Extracts concern and benefit phrases from the interviews
   *exactly as the report pipeline extracts them from reports*, then assigns
   them to **the paper's themes**: its frozen clusters and lenses (no
   re-clustering). It
   compares cluster and lens shares with AI and non-AI reports, and adds
   interview "pseudo-documents" to the report EMD/MDS map.
2. **Quotes.** Picks candidate quotes for each lens and cluster: the answers
   closest to each cluster centre. It also groups interview phrases that sit
   far from every report theme, as candidates for what the reports don't record.
3. **Linked evaluations.** Extracts places where a participant *explicitly*
   connects a benefit to a concern ("faster development, but I no longer
   understand my own codebase"), plus any response they describe (a boundary,
   a checking habit, a changed practice). Both halves are placed on the
   pipeline's clusters, giving a benefit-lens × concern-lens matrix. This is
   something the concern/benefit pipeline can't represent.

## Two things come from outside this repo

**1. How phrases are extracted: always from Neil's pipeline.** Nothing about
the report pipeline is copied into this repo. Its *settings and code* are read
from a local clone of `dods-pub-dialogue`. This needs no run of his pipeline,
just the clone.

| What | Read from |
|---|---|
| Extraction function | `vongole.functions.phrases.llm_extract_phrases`, the function the `02_extract` stage calls |
| Extraction arguments (prompt, model, word limits, sentinels…) | the `llm_extract_phrases` calls in `02_extract.md`, resolved from `_data/02_extract/parameters.yml` and `_data/corpus/constants.yml` as the stage resolves them |
| Embedding model, L2 normalisation | `_data/02_embed/parameters.yml` |
| EMD, MDS, PERMANOVA code | `analysis/emd.py` in the clone |

**2. The paper's themes: from one of two sources** (`themes:` in `config.yml`).

| Source | What it is | Use it for |
|---|---|---|
| `dods` | the clone's `_data/corpus/` stores (records, codebook, lenses; optionally shared structure and distances) | the real analysis, once the paper's run is done |
| `bundle` | a folder of plain files exported from **any** run | trialling now, before Neil's run is finished |

A **bundle** contains:

- `bundle.yml` (name, source, `trial: true/false`, AI label, embedding model)
- `report_phrases.csv`: each phrase with its kind, cluster, report, technology
  and year
- `labels_<kind>.csv`: cluster labels and descriptions
- `lens_weights_<kind>.csv`: lens weights, one row per cluster
- optionally `cross_cutting_<kind>.csv` and `centroids_<kind>.npy`

`scripts/make_bundle.py` makes bundles:

```bash
# from the earlier pub-dialogue code's outputs/ folder (e.g. the November run)
python scripts/make_bundle.py from-pub-dialogue path/to/outputs themes/nov-run
# from a dods-pub-dialogue clone with saved stages (add --final only for the paper's run)
python scripts/make_bundle.py from-dods ../dods-pub-dialogue themes/dods-export
```

If a bundle has no centroids, notebook 01 embeds its report phrases once (with
Neil's embedding model, so they share a space with the interview phrases) and
rebuilds the centres as member means, which is what k-means converges to.
Bundles hold report phrase text, so `themes/` is gitignored.

**Trials are labelled.** Results from a bundle marked `trial: true` go to
folders named `compare__TRIAL-<bundle>` and `linked__TRIAL-<bundle>`, and
their figures, tables, quote packs and stamps say TRIAL. Results from the
paper's run go to `compare__dods`. Switching source is one line in
`config.yml`; re-run notebook 01, then 02 and 03.

**What trial results are good for.** A bundle from an earlier run lets you
test the whole workflow and get a feel for the results. But its themes were
built from report phrases extracted with *that* run's settings, while the
interviews are always extracted with Neil's current ones. So trial numbers
aren't comparable to final ones.

**Safeguards:**

- Notebook 01 records the clone's commit, a hash of the extraction and
  embedding settings, and a fingerprint of the themes. Notebooks 02 and 03
  refuse to run if either has changed since.
- Notebook 02 checks that each report phrase is placed back in its own cluster.
  - From `dods` stores this should be 100%.
  - From a bundle with rebuilt centres it's close to, but not exactly, 100%,
    because phrases are re-embedded and k-means boundaries are sensitive.
    Well below ~95% means something doesn't line up.
- It also checks recomputed report distances against the saved `06_distance`
  matrix, when there is one.

### Notes on the report pipeline (at commit `ac7a01d`, 21 Dec 2026)

Reading Neil's code shows three places where what runs differs from what his
parameters and write-up say. This repo follows **what runs**, so interviews and
reports are treated the same, and these are worth raising with Neil:

- **Temperature:** `02_extract` doesn't pass one, so vongole's default (0.2)
  applies, not 0.
- **Input cap:** `char_cap` (8,000) is passed but not used. vongole truncates
  input at 4,000 characters internally. Interview sections are split to fit
  under 4,000, so no interview text is lost.
- **Tech-word filter:** the 29-term list is declared in the parameters but no
  stage applies it. Set `apply_dods_tech_filter: true` if the pipeline starts
  applying it.

If Neil changes any of these in his stage config or in vongole, this repo picks
the change up automatically. Notebook 02 will then ask you to re-run
notebook 01.

**Interview-specific filter:** phrases naming products or companies (Claude,
ChatGPT, Anthropic, …) are always dropped. Reports rarely name products, so
such phrases would have no counterpart in the report clusters. The drops are
counted in the yield table.

## Setup

Clone this repo and `dods-pub-dialogue` side by side, so the default
`dods_repo: ../dods-pub-dialogue` path works:

```bash
git clone https://github.com/mlatcl/dods-pub-dialogue
git clone <this repo> dialogue-interviews && cd dialogue-interviews
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
nbstripout --install          # strips notebook outputs on commit (quotes stay out of git)
pytest                        # no data or API key needed
DODS_REPO=../dods-pub-dialogue pytest   # also checks against the real clone
```

Then:

- **Choose the themes.**
  - *To trial now:* make a bundle from an earlier run's output folder (see
    above) and point `themes.bundle` at it. This is the default
    (`themes/trial-bundle`).
  - *For the real thing:* set `themes.source: dods`. That needs a clone where
    Neil's stages have been run and saved: at least `02_extract`, `02_embed`,
    `03_cluster` and `04_grain`, with `05_shared` and `06_distance` optional.
    Or use a bundle he exports from that run with `--final`.
- **Download the interviews.** Get `transcripts.parquet` from
  [anthropic.com/institute/your-thoughts-on-ai/download](https://www.anthropic.com/institute/your-thoughts-on-ai/download/)
  and put it in `data/`.
- **Other paths.** If your paths differ, create `config.local.yml` (gitignored),
  which overrides `config.yml`:

```yaml
dods_repo: ~/code/dods-pub-dialogue
transcripts_path: ~/Downloads/transcripts.parquet
```

**Dataset terms:** don't try to identify or contact participants, cite quotes by
interview ID only, and credit the dataset:

> Handa, K. et al. (2026). *What Half a Million People Want from AI.* Anthropic.
> https://institute.anthropic.com/your-thoughts-on-ai/ — data licensed CC BY 4.0.

## API key

The key is **never** written in code, config or notebook output.
`dialogue_interviews.secrets.ensure_api_key` looks in three places, in order:

1. the `OPENAI_API_KEY` environment variable, if already set;
2. a `.env` file (gitignored; see `.env.example`);
3. a hidden `getpass` prompt.

It prints only where the key came from. A test fails if anything resembling a
key appears in a tracked file.

## Workflow

| Notebook | API? | What it does |
|---|---|---|
| `01_extract_and_embed` | yes | Shows the report pipeline's settings and the themes in use. Splits interviews into question sections. Extracts phrases through vongole with the pipeline's arguments and embeds them. For a bundle, also embeds its report phrases once. Writes a manifest. |
| `02_compare_and_quotes` | no | Runs the placement sanity check, places the interview phrases, and builds the cluster/lens comparison, cross-cutting share, distance map (Neil's EMD code), quotes and far-from-report groups. |
| `03_linked_evaluations` | yes | Extracts linked evaluations (one call per interview) and checks evidence. Places both halves and builds the lens matrix with baselines and bootstrap intervals. Writes examples, responses, a hand-validation sheet and an optional report contrast. |

Run them in order on the same sample. Results go to `results/<run_name>/`. Each
API step caches and resumes, so re-running only pays for what is missing or
failed. Notebooks are paired `.py` (jupytext) and `.ipynb` files. Edit either
and run `jupytext --sync notebooks/*.py`.

**Pilot first.** `config.yml` samples 300 UK interviews by default
(`sample_per_country`). Set it to `null` for the full run. As a rough guide, all
~4,700 English UK interviews across the seven evaluative sections come to about
30,000 chunks and ~60,000 extraction calls, around 2¼ hours at 450 calls/min.
Notebook 01 prints a cost estimate before calling anything.

## How interviews are chunked

The interview guide asks nine questions in a fixed order, with follow-ups in
between. Each chunk is **one question section**: the main question plus
everything the participant said before the next main question.

- Sections are detected in guide order. The segmenter looks at most two
  questions ahead, so wording used in passing can't skip sections. On UK English
  interviews, all nine sections are found in ~97% of interviews.
- The interviewer's recap of the previous answer is dropped from the question
  text, so it doesn't leak into the next section.
- Long sections are split at turn or word boundaries to fit vongole's
  4,000-character input cap.
- Sections with fewer than `min_answer_words` (8) participant words are skipped.
- The two usage questions (last use, most memorable moment) are left out by
  default. Add them in `config.yml` if wanted.

The text sent to the extractor is `Question: …\nAnswer: …`. Reports are
third-person synthesis paragraphs, so this difference in input is part of what
the comparison measures. Say so in the write-up.

## Linked evaluations (notebook 03)

One call per interview. The model sees each main question and the
participant's answers, and returns JSON links with these fields:

- `benefit` and `concern`: short, technology-neutral phrases
- `link_type`: one of same mechanism, conditional, distributional,
  collective, over time, or changes the value of the activity
- `relationship`: one sentence on how the participant connects them
- `response` and `response_type`: how they handle the tension, if they say
- `basis`: own experience, others' experience, or speculation
- `evidence`: 1–2 verbatim quotes

Guards built in:

- **Explicit links only.** The prompt forbids pairing a benefit and a concern
  just because both appear. The guide asks for good and bad stories separately,
  so co-occurrence is designed in.
- **Evidence check.** Every quote is matched against the participant's own
  words. Links whose evidence isn't found are dropped, and interviewer text is
  never accepted as evidence.
- **Two baselines for the matrix.** *Lift vs independence* asks whether a
  benefit lens is linked to a concern lens more than their overall frequencies
  predict. *Lift vs co-mention* asks whether people link a pair more than it
  turns up together in the same interviews. Bootstrap intervals resample
  interviews.
- **Validation sheet.** `validation_sheet.xlsx` has a random sample of
  interviews. Coders read each interview first and note missed links, then
  judge each extracted link. Save the file as `validation_sheet_coded.xlsx` and
  re-run the cell to get precision and recall. Pilot `gpt-4o-mini` against a
  stronger model (`linked_model`).
- **Optional contrast.** Set `linked_report_chunks` to run the same task,
  reworded for synthesis paragraphs, on a sample of the pipeline's report
  chunks. Do reports record links at all?

## Caveats for the write-up

- Participants are self-selected Claude users who chose to make their
  interviews public. They are not a representative UK sample.
- The interview questions shape the answers. `section_lens_profile_*.csv` shows
  which question feeds which lens.
- Quotes and linked-evaluation examples are **candidates** to read and choose
  from.
- Nothing is reportable until it has been run against the paper's themes (not
  a trial bundle) and, for notebook 03, the validation sheet is coded.

## Layout

```
dialogue_interviews/   dods, themes, access, extract, secrets, place, compare, quotes, linked
scripts/make_bundle.py make a themes bundle from an earlier run or a dods clone
notebooks/             01_extract_and_embed, 02_compare_and_quotes, 03_linked_evaluations (.py + .ipynb)
tests/                 unit tests, with a small fixture shaped like dods-pub-dialogue
config.yml             settings; override locally in config.local.yml
```

**Tested so far:**

- The `dods` loader was tested against synthetic stores built with Neil's own
  clustering and distance functions, in the shapes his stage pages declare.
  His stages hadn't been fully run when this was written, so check the first
  real run with notebook 02's sanity checks.
- The bundle converter was tested on a real pub-dialogue `outputs/` folder.
