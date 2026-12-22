"""Reading dods-pub-dialogue settings and stores, and calling vongole as the stage does.

Uses a small fixture shaped like the real repo. Set DODS_REPO to a real
checkout to also run the checks marked ``real``.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dialogue_interviews import compare, dods, extract, place

FIXTURE = Path(__file__).parent / "fixtures" / "dods"
REAL = os.environ.get("DODS_REPO")


@pytest.fixture
def pipe():
    return dods.load_pipeline(FIXTURE)


def test_reads_extract_calls_once_per_kind_despite_yaml_anchors(pipe):
    assert set(pipe.extract_calls) == {"concern", "benefit"}
    assert pipe.extract_calls["concern"].row_args["prompt_template"] == "concern_prompt_A_current"
    assert pipe.embedding_model == "text-embedding-3-large" and pipe.l2_normalise
    assert pipe.ai_label == "AI" and "carbon capture" in pipe.tech_words


def test_kwargs_resolve_row_then_parameters_then_constants(pipe):
    row = {"text": "T", "unit_id": "u1", "doc_id": "d1", "filename": "f", "technology": "x", "year": 1}
    kw = pipe.extract_kwargs("concern", row)
    assert kw["text"] == "T" and kw["chunk_id"] == "u1"
    assert kw["prompt_template"].startswith("Extract concerns")
    assert kw["min_words"] == 3 and kw["model"] == "gpt-4o-mini"
    assert kw["sentinel_concern"] == "NO_CONCERN"          # from constants
    assert kw["kinds"] == ["concern"]
    assert "temperature" not in kw                        # the stage passes none


def test_unresolvable_argument_is_an_error(pipe):
    pipe.extract_calls["concern"].row_args["model"] = "no_such_field"
    with pytest.raises(KeyError):
        pipe.extract_kwargs("concern", {"text": "t", "unit_id": "u"})


def test_settings_hash_tracks_prompt_changes(tmp_path):
    root = tmp_path / "dods"
    shutil.copytree(FIXTURE, root)
    h1 = dods.load_pipeline(root).settings_hash()
    p = root / "_data" / "02_extract" / "parameters.yml"
    p.write_text(p.read_text().replace("Extract concerns.", "Extract worries."))
    assert dods.load_pipeline(root).settings_hash() != h1


def _fake_complete(reply):
    seen = {}

    def complete(prompt, *, model, temperature, system_prompt=None, **kw):
        seen.update(prompt=prompt, model=model, temperature=temperature, system=system_prompt)
        return reply
    return complete, seen


def test_extraction_goes_through_vongole_with_stage_arguments(pipe):
    complete, seen = _fake_complete(
        "loss of meaningful creative work\nClaude makes me lazy\ntoo short\n"
        "nuclear waste lasting for many generations")
    row = {"text": "x" * 5000, "unit_id": "i1::better::0", "doc_id": "i1", "filename": "i1",
           "technology": "Interviews", "year": 2026}
    rec = extract.extract_chunk(row, "concern", pipe, complete, apply_dods_tech_filter=False)
    # vongole renders the template and truncates input itself
    para = seen["prompt"].split("Paragraph:\n", 1)[1]
    assert para.strip() == "x" * dods.VONGOLE_TEXT_CAP
    assert seen["model"] == "gpt-4o-mini" and seen["system"]
    # 3-10 word rule applied by vongole; product names by us; pipeline tech words left alone
    assert "too short" not in rec["retained"]
    assert rec["retained"] == ["loss of meaningful creative work", "nuclear waste lasting for many generations"]
    assert rec["dropped"] == [["Claude makes me lazy", "claude"]]
    rec2 = extract.extract_chunk(row, "concern", pipe, complete, apply_dods_tech_filter=True)
    assert rec2["retained"] == ["loss of meaningful creative work"]


def test_extraction_errors_are_recorded(pipe):
    def boom(prompt, **kw):
        raise TimeoutError("slow")
    rec = extract.extract_chunk({"text": "t", "unit_id": "u"}, "benefit", pipe, boom)
    assert rec["error"].startswith("TimeoutError") and rec["retained"] == []


# ---------------------------------------------------------------------------
# Stores
# ---------------------------------------------------------------------------

def write_stores(corpus: Path, n_per=40, K=4, dim=16, seed=0, with_distance=True):
    """Synthetic stores in the shapes the dods stages write."""
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(seed)
    phrases, kinds, docs, techs, years, embs = [], [], [], [], [], []
    for kind in dods.KINDS:
        centres = rng.normal(size=(K, dim)) * 3
        for d in range(6):
            tech = "AI" if d < 3 else ("Nuclear" if d < 5 else "Quantum")
            for _ in range(n_per):
                k = rng.integers(K)
                embs.append(centres[k] + rng.normal(size=dim))
                phrases.append(f"{kind} phrase {len(phrases)}")
                kinds.append(kind); docs.append(f"doc{d}"); techs.append(tech); years.append(2020)
    E = np.asarray(embs)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    pd.DataFrame({"phrases": [phrases], "embeddings": [E.tolist()], "doc_ids": [docs],
                  "technologies": [techs], "years": [years], "kinds": [kinds],
                  "phrase_ids": [list(range(len(phrases)))]},
                 index=pd.Index(["corpus"], name="Name")).to_parquet(corpus / "records.parquet")
    ids = np.full(len(phrases), -1)
    cb = {}
    for kind in dods.KINDS:
        m = np.array(kinds) == kind
        km = KMeans(K, random_state=42, n_init=10).fit(E[m])
        ids[m] = km.labels_
        c = km.cluster_centers_
        cb[f"{kind}_centroids"] = [(c / np.linalg.norm(c, axis=1, keepdims=True)).tolist()]
        cb[f"{kind}_labels"] = [[{"label": f"{kind} label {i}", "description": "d"} for i in range(K)]]
    cb["cluster_ids"] = [ids.tolist()]
    pd.DataFrame(cb, index=pd.Index(["corpus"], name="Name")).to_parquet(corpus / "codebook.parquet")
    lz = {"Name": "corpus"}
    for kind in dods.KINDS:
        W = rng.dirichlet(np.ones(3), size=K)
        lz[f"{kind}_soft_weights"] = W.tolist()
        lz[f"{kind}_lens_names"] = [f"{kind} lens {j}" for j in range(3)]
    (corpus / "lenses.yml").write_text(yaml.safe_dump([lz]))
    (corpus / "shared_structure.yml").write_text(yaml.safe_dump([{
        "Name": "corpus", "concern_shared": {"cross_cutting": [True, False, True, False]},
        "benefit_shared": {"cross_cutting": [False] * K}}]))
    return E, ids


def test_store_loader_and_exact_placement(tmp_path):
    root = tmp_path / "dods"
    shutil.copytree(FIXTURE, root)
    write_stores(root / "_data" / "corpus")
    pipe = dods.load_pipeline(root)
    st = dods.load_stores(pipe)
    for kind in dods.KINDS:
        s = st[kind]
        assert s.n_clusters == 4 and s.lens_weights.shape == (4, 3)
        assert s.labels[0] == f"{kind} label 0"
        placed = place.assign(s.embeddings, s.centroids, s.centroids_raw)
        assert place.sanity_check(s.phrases["cluster_id"], placed)["agreement"] == 1.0
    assert st.concern.cross_cutting.tolist() == [True, False, True, False]
    assert st.concern.emd_matrix is None  # no 06_distance store written
    assert "records.parquet" in st.fingerprint


def test_store_misalignment_is_caught(tmp_path):
    root = tmp_path / "dods"
    shutil.copytree(FIXTURE, root)
    corpus = root / "_data" / "corpus"
    write_stores(corpus)
    cb = pd.read_parquet(corpus / "codebook.parquet")
    cb.at["corpus", "cluster_ids"] = list(cb.at["corpus", "cluster_ids"])[:-1]
    cb.to_parquet(corpus / "codebook.parquet")
    with pytest.raises(ValueError, match="don't line up"):
        dods.load_stores(dods.load_pipeline(root))


def test_missing_stores_message(tmp_path):
    root = tmp_path / "dods"
    shutil.copytree(FIXTURE, root)
    with pytest.raises(FileNotFoundError, match="Missing stores"):
        dods.load_stores(dods.load_pipeline(root))


# ---------------------------------------------------------------------------
# Comparison maths
# ---------------------------------------------------------------------------

def _report_phrases():
    return pd.DataFrame({
        "cluster_id": [0, 0, 1, 2, 2, 2, 1, 0],
        "technology": ["AI", "AI", "AI", "Nuclear", "Nuclear", "Quantum", "Quantum", "Data"],
        "doc_id": list("aabccdde"),
    })


def test_baselines_and_lens_shares():
    rp = _report_phrases()
    ct = compare.cluster_comparison([0, 0, 1, 2], rp, {0: "a", 1: "b", 2: "c"}, 3)
    np.testing.assert_allclose(ct["interviews"], [0.5, 0.25, 0.25])
    np.testing.assert_allclose(ct["ai_reports"], [2 / 3, 1 / 3, 0])
    np.testing.assert_allclose(ct["nonai_pooled"], [0.2, 0.2, 0.6])
    np.testing.assert_allclose(ct["nonai_tech_weighted"], [1 / 3, 1 / 6, 1 / 2])
    W = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    lt = compare.lens_comparison(ct, W, ["L1", "L2"]).set_index("lens")
    assert lt.loc["L1", "interviews"] == pytest.approx(0.625)


def test_report_counts_sorted_like_06_distance():
    C, docs, tech = compare.report_counts(_report_phrases(), 3)
    assert docs == sorted(docs) and C.sum() == 8 and tech[0] == "AI"


class _MiniEMD:
    """Classical MDS as in dods analysis.emd, for testing the projection."""

    @staticmethod
    def classical_mds(d, n_components=2):
        n = d.shape[0]
        h = np.eye(n) - 1.0 / n
        b = h @ (-0.5 * d ** 2) @ h
        w, v = np.linalg.eigh(b)
        o = np.argsort(w)[::-1][:n_components]
        return {"coords": (v[:, o] * np.sqrt(w[o])).tolist(), "eigenvalues": w[o].tolist(),
                "variance_explained": (w[o] / w[w > 0].sum()).tolist()}


def test_mds_projection_recovers_reference_points():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(20, 2)) * [3, 1]
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    proj = compare.project_mds(_MiniEMD, D, D[:5])
    np.testing.assert_allclose(proj["new_coords"], proj["ref_coords"][:5], atol=1e-8)
    new = np.array([[0.5, -0.2]])
    d_new = np.linalg.norm(new[:, None] - pts[None], axis=2)
    y = compare.project_mds(_MiniEMD, D, d_new)["new_coords"]
    np.testing.assert_allclose(np.linalg.norm(proj["ref_coords"] - y, axis=1), d_new[0], atol=1e-6)


def test_interview_group_names():
    assert compare.interview_group("interviews_GB_003") == "Interviews GB"


# ---------------------------------------------------------------------------
# Against a real checkout (optional)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not REAL, reason="set DODS_REPO to a dods-pub-dialogue checkout")
def test_real_checkout_settings_and_emd():
    p = dods.load_pipeline(REAL)
    s = p.settings_summary()
    for kind in dods.KINDS:
        assert "<<TEXT>>" in s["extract"][kind]["prompt_template"]
    emd = p.import_emd()
    c = emd.cosine_ground_cost(np.eye(3))
    D = emd.emd_distance_matrix(np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], float), c)
    assert D[0, 1] == pytest.approx(1.0) and D[0, 2] == pytest.approx(0.5)


@pytest.mark.skipif(not REAL, reason="set DODS_REPO to a dods-pub-dialogue checkout")
def test_real_distance_analysis_on_synthetic_stores(tmp_path):
    emd = dods.load_pipeline(REAL).import_emd()
    root = tmp_path / "dods"
    shutil.copytree(FIXTURE, root)
    write_stores(root / "_data" / "corpus")
    st = dods.load_stores(dods.load_pipeline(root))
    s = st.concern
    ip = s.phrases.sample(120, random_state=0).assign(
        pseudo_doc=lambda d: ["interviews_GB_001"] * 60 + ["interviews_GB_002"] * 60)
    res = compare.distance_analysis(emd, s, ip, min_interview_phrases=50, n_perm=99)
    assert (res["points"]["group"] == "Interviews GB").sum() == 2
    assert set(res["permanova"]["comparison"]) >= {"AI vs Non-AI", "Interviews GB vs AI"}
