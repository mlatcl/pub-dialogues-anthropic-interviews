"""Theme sources: bundles (for trialling) and the dods stores."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

from dialogue_interviews import dods, place, themes
from tests.test_dods import FIXTURE, write_stores


def _bundle_inputs(seed=0, K=5, n=300, dim=12, with_centroids=False):
    rng = np.random.default_rng(seed)
    frames, per_kind, embs = [], {}, {}
    for kind in themes.KINDS:
        centres = rng.normal(size=(K, dim)) * 3
        y = rng.integers(0, K, n)
        X = themes.l2(centres[y] + rng.normal(size=(n, dim)))
        km = KMeans(K, random_state=0, n_init=10).fit(X)
        embs[kind] = X
        frames.append(pd.DataFrame({"kind": kind, "phrase": [f"{kind} {i}" for i in range(n)],
                                    "cluster_id": km.labels_, "doc_id": [f"d{i % 7}" for i in range(n)],
                                    "technology": ["AI" if i % 7 < 3 else "Nuclear" for i in range(n)],
                                    "year": 2020}))
        per_kind[kind] = {"labels": [(f"{kind} label {k}", "desc") for k in range(K)],
                          "lens_names": ["L1", "L2"], "lens_weights": rng.dirichlet([1, 1], size=K),
                          "cross_cutting": [k % 2 == 0 for k in range(K)],
                          "centroids": themes.l2(km.cluster_centers_) if with_centroids else None}
    return pd.concat(frames, ignore_index=True), per_kind, embs


def test_bundle_roundtrip_and_rebuilt_centroids_reproduce_kmeans(tmp_path):
    phrases, per_kind, embs = _bundle_inputs()
    out = themes.write_bundle(tmp_path / "b", phrases, per_kind, name="t", description="test",
                              source="unit test")
    th = themes.read_bundle(out)
    assert th.trial and th.source == "bundle:t" and th.tag == "TRIAL-t"
    assert th.embedding_model is None              # no centroids shipped
    for kind in themes.KINDS:
        t = th[kind]
        assert t.centroids is None and t.n_clusters == 5 and t.lens_names == ["L1", "L2"]
        assert t.cross_cutting.tolist() == [True, False, True, False, True]
        themes.attach_embeddings(t, embs[kind])
        placed = place.assign(t.embeddings, t.centroids, t.centroids_raw)
        assert place.sanity_check(t.phrases["cluster_id"], placed)["agreement"] == 1.0


def test_bundle_with_centroids_checks_embedding_space(tmp_path):
    phrases, per_kind, _ = _bundle_inputs(with_centroids=True)
    out = themes.write_bundle(tmp_path / "b", phrases, per_kind, name="t", description="",
                              source="x", embedding_model="text-embedding-3-small")
    pipe = dods.load_pipeline(FIXTURE)                     # embeds with -3-large
    with pytest.raises(ValueError, match="space"):
        themes.load_themes("bundle", pipe, out)
    out2 = themes.write_bundle(tmp_path / "b2", phrases, per_kind, name="t", description="",
                               source="x", embedding_model="text-embedding-3-large")
    th = themes.load_themes("bundle", pipe, out2)
    assert th.concern.centroids.shape == (5, 12)


def test_ensure_report_embeddings_refuses_when_not_embedded(tmp_path):
    phrases, per_kind, _ = _bundle_inputs()
    th = themes.read_bundle(themes.write_bundle(tmp_path / "b", phrases, per_kind, name="t",
                                                description="", source="x"))
    with pytest.raises(RuntimeError, match="notebook 01"):
        themes.ensure_report_embeddings(th, dods.load_pipeline(FIXTURE), tmp_path, embed=False)


def test_ensure_report_embeddings_uses_cache(tmp_path):
    from dialogue_interviews.extract import EmbeddingCache

    phrases, per_kind, embs = _bundle_inputs()
    th = themes.read_bundle(themes.write_bundle(tmp_path / "b", phrases, per_kind, name="t",
                                                description="", source="x"))
    cache = EmbeddingCache(tmp_path / "run" / themes.report_embedding_cache_name(th))
    for kind in themes.KINDS:
        cache.add(th[kind].phrases["phrase"].tolist(), embs[kind])
    cache.save()
    themes.ensure_report_embeddings(th, dods.load_pipeline(FIXTURE), tmp_path / "run", embed=False)
    assert th.concern.ready and th.benefit.ready


def test_unknown_source_and_missing_bundle(tmp_path):
    with pytest.raises(ValueError):
        themes.load_themes("elsewhere")
    with pytest.raises(FileNotFoundError):
        themes.read_bundle(tmp_path)


def test_convert_pub_dialogue_outputs(tmp_path):
    """A folder shaped like the earlier pub-dialogue code's outputs/."""
    o = tmp_path / "outputs"
    o.mkdir()
    rng = np.random.default_rng(1)
    for kind, pre, L in (("concern", "", 3), ("benefit", "benefit_", 2)):
        n, K = 40, 4
        pd.DataFrame({"chunk_id": range(n), kind: [f"{kind} phrase {i}" for i in range(n)],
                      "technology": "x", "year": 2019, "source_file": [f"r{i % 5}.pdf" for i in range(n)],
                      f"{kind}_id": range(n), "technology_meta": ["AI", "Data"] * (n // 2),
                      "cluster_id": rng.integers(0, K, n)}).to_csv(o / f"extracted_{kind}s.csv", index=False)
        (o / f"{pre}cluster_labels.json").write_text(json.dumps(
            {str(k): {"label": f"{kind} {k}", "description": "d", "success": True} for k in range(K)}))
        np.save(o / f"{pre}mixture_weights.npy", rng.dirichlet(np.ones(L), size=K))
        (o / f"{pre}mixture_lens_names.json").write_text(json.dumps([f"lens {j}" for j in range(L)]))
    pd.DataFrame({"cluster_id": range(4), "cross_cutting": [True, True, False, False]}).to_csv(
        o / "cluster_crosscutting_concern.csv", index=False)
    out = themes.bundle_from_pub_dialogue_outputs(o, tmp_path / "bundle")
    th = themes.read_bundle(out)
    assert th.trial and len(th.concern.phrases) == 40 and th.benefit.lens_names == ["lens 0", "lens 1"]
    assert set(th.concern.phrases["technology"]) == {"AI", "Data"}      # technology_meta used
    assert th.concern.cross_cutting.tolist() == [True, True, False, False]
    assert th.benefit.cross_cutting is None


def test_bundle_from_dods_roundtrip(tmp_path):
    root = tmp_path / "dods"
    shutil.copytree(FIXTURE, root)
    write_stores(root / "_data" / "corpus")
    pipe = dods.load_pipeline(root)
    src = dods.load_stores(pipe)
    assert not src.trial and src.source == "dods"
    th = themes.read_bundle(themes.bundle_from_dods(pipe, tmp_path / "exp"))
    assert th.trial and th.embedding_model == pipe.embedding_model
    for kind in themes.KINDS:
        np.testing.assert_allclose(th[kind].centroids, src[kind].centroids, atol=1e-10)
        np.testing.assert_allclose(th[kind].lens_weights, src[kind].lens_weights)
        assert th[kind].labels == src[kind].labels
    final = themes.read_bundle(themes.bundle_from_dods(pipe, tmp_path / "fin", trial=False))
    assert not final.trial and final.tag == "bundle-fin"
