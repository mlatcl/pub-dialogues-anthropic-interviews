"""The paper's themes: clusters, labels and lenses that interviews are placed on.

Two sources, chosen in ``config.yml`` (``themes.source``):

* ``dods``: the stores of the dods-pub-dialogue pipeline
  (``_data/corpus/``). This is the real thing, once the paper's run is done.
* ``bundle``: a folder of plain files from **any** run, for trialling before
  that. Anything made from a bundle marked ``trial: true`` is labelled TRIAL
  in its folder name, figures and stamps.

A bundle holds:

    bundle.yml               name, description, source, trial, ai_label, embedding_model
    report_phrases.csv       kind, phrase, cluster_id, doc_id, technology, year
    labels_<kind>.csv        cluster_id, label, description
    lens_weights_<kind>.csv  cluster_id, then one column per lens (rows sum to 1)
    cross_cutting_<kind>.csv optional: cluster_id, cross_cutting
    centroids_<kind>.npy     optional: (K, dim), in the bundle's embedding_model space

Bundles hold report phrase text, so they are kept out of git (``themes/``).
If a bundle has no centroids, notebook 01 embeds its report phrases once with
the pipeline's embedding model and rebuilds them as member means: exactly what
k-means converges to.

Converters: ``bundle_from_pub_dialogue_outputs`` (an ``outputs/`` folder of
the earlier pub-dialogue code) and ``bundle_from_dods`` (export Neil's stores
to share them).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

KINDS = ("concern", "benefit")


@dataclass
class KindThemes:
    kind: str
    phrases: pd.DataFrame                    # phrase, doc_id, technology, year, cluster_id
    labels: Dict[int, str]
    descriptions: Dict[int, str]
    lens_names: List[str]
    lens_weights: np.ndarray                 # (K, L)
    embeddings: Optional[np.ndarray] = None  # (n, dim), aligned with phrases
    centroids: Optional[np.ndarray] = None   # (K, dim), L2-normalised
    centroids_raw: Optional[np.ndarray] = None  # (K, dim), member means (k-means' own rule)
    cross_cutting: Optional[np.ndarray] = None
    emd_matrix: Optional[np.ndarray] = None  # saved report x report EMD (dods only)
    roster: Optional[pd.DataFrame] = None

    @property
    def n_clusters(self) -> int:
        return self.lens_weights.shape[0]

    @property
    def ready(self) -> bool:
        return self.centroids is not None and self.embeddings is not None


@dataclass
class Themes:
    concern: KindThemes
    benefit: KindThemes
    source: str                      # "dods" or "bundle:<name>"
    trial: bool
    ai_label: str = "AI"
    embedding_model: Optional[str] = None   # space the centroids live in (None: rebuilt here)
    fingerprint: Dict[str, str] = field(default_factory=dict)
    description: str = ""

    def __getitem__(self, kind: str) -> KindThemes:
        return getattr(self, kind)

    @property
    def tag(self) -> str:
        """Short label for folders and figures."""
        name = self.source.replace(":", "-")
        return f"TRIAL-{self.source.split(':', 1)[-1]}" if self.trial else name


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def member_means(embeddings: np.ndarray, cluster_ids: np.ndarray, K: int,
                 fallback: Optional[np.ndarray] = None) -> np.ndarray:
    """Mean of each cluster's L2-normalised member embeddings."""
    X = l2(embeddings)
    ids = np.asarray(cluster_ids, int)
    rows = []
    for k in range(K):
        m = ids == k
        if m.any():
            rows.append(X[m].mean(axis=0))
        elif fallback is not None:
            rows.append(fallback[k])
        else:
            raise ValueError(f"cluster {k} has no member phrases and no stored centroid")
    return np.vstack(rows)


def attach_embeddings(t: KindThemes, embeddings: np.ndarray) -> None:
    """Add report-phrase embeddings; rebuild centroids if the source had none."""
    t.embeddings = np.asarray(embeddings, dtype=float)
    ids = t.phrases["cluster_id"].to_numpy()
    if t.centroids is None:
        t.centroids_raw = member_means(t.embeddings, ids, t.n_clusters)
        t.centroids = l2(t.centroids_raw)
    else:
        t.centroids_raw = member_means(t.embeddings, ids, t.n_clusters, fallback=t.centroids)


# ---------------------------------------------------------------------------
# Bundles
# ---------------------------------------------------------------------------

def write_bundle(out: Path, phrases: pd.DataFrame, per_kind: Dict[str, dict], *, name: str,
                 description: str, source: str, trial: bool = True, ai_label: str = "AI",
                 embedding_model: Optional[str] = None) -> Path:
    """Write a bundle folder.

    ``phrases`` has columns kind, phrase, cluster_id, doc_id, technology, year.
    ``per_kind[kind]`` has ``labels`` (list of (label, description)),
    ``lens_names``, ``lens_weights`` (K x L) and optionally ``cross_cutting``
    (K bools) and ``centroids`` (K x dim; then give ``embedding_model``).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["kind", "phrase", "cluster_id", "doc_id", "technology", "year"]
    phrases[cols].to_csv(out / "report_phrases.csv", index=False)
    has_centroids = False
    for kind, d in per_kind.items():
        K = len(d["labels"])
        pd.DataFrame({"cluster_id": range(K), "label": [l for l, _ in d["labels"]],
                      "description": [s for _, s in d["labels"]]}).to_csv(out / f"labels_{kind}.csv", index=False)
        W = pd.DataFrame(np.asarray(d["lens_weights"], float), columns=list(d["lens_names"]))
        W.insert(0, "cluster_id", range(K))
        W.to_csv(out / f"lens_weights_{kind}.csv", index=False)
        if d.get("cross_cutting") is not None:
            pd.DataFrame({"cluster_id": range(K), "cross_cutting": list(map(bool, d["cross_cutting"]))}
                         ).to_csv(out / f"cross_cutting_{kind}.csv", index=False)
        if d.get("centroids") is not None:
            np.save(out / f"centroids_{kind}.npy", np.asarray(d["centroids"], float))
            has_centroids = True
    meta = {"name": name, "description": description, "source": source, "trial": bool(trial),
            "ai_label": ai_label, "embedding_model": embedding_model if has_centroids else None,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "counts": {k: int((phrases["kind"] == k).sum()) for k in KINDS}}
    (out / "bundle.yml").write_text(yaml.safe_dump(meta, sort_keys=False))
    return out


def read_bundle(path: Path) -> Themes:
    path = Path(path).expanduser().resolve()
    meta_path = path / "bundle.yml"
    if not meta_path.exists():
        raise FileNotFoundError(f"{path} is not a themes bundle (no bundle.yml)")
    meta = yaml.safe_load(meta_path.read_text())
    phrases = pd.read_csv(path / "report_phrases.csv", dtype={"doc_id": str, "technology": str})
    kinds = {}
    for kind in KINDS:
        sub = phrases[phrases["kind"] == kind].reset_index(drop=True)
        lab = pd.read_csv(path / f"labels_{kind}.csv").sort_values("cluster_id")
        W = pd.read_csv(path / f"lens_weights_{kind}.csv").sort_values("cluster_id")
        names = [c for c in W.columns if c != "cluster_id"]
        Wm = W[names].to_numpy(float)
        K = len(Wm)
        if len(lab) != K or sub["cluster_id"].max() >= K:
            raise ValueError(f"{kind}: labels, lens weights and phrase cluster ids disagree on K")
        cc_path = path / f"cross_cutting_{kind}.csv"
        cent_path = path / f"centroids_{kind}.npy"
        kinds[kind] = KindThemes(
            kind=kind, phrases=sub,
            labels=dict(zip(lab["cluster_id"].astype(int), lab["label"].astype(str))),
            descriptions=dict(zip(lab["cluster_id"].astype(int), lab["description"].fillna("").astype(str))),
            lens_names=names, lens_weights=Wm,
            cross_cutting=(pd.read_csv(cc_path).sort_values("cluster_id")["cross_cutting"].astype(bool).to_numpy()
                           if cc_path.exists() else None),
            centroids=l2(np.load(cent_path)) if cent_path.exists() else None)
    fp = {f.name: _sha(f) for f in sorted(path.iterdir()) if f.is_file()}
    return Themes(kinds["concern"], kinds["benefit"], source=f"bundle:{meta.get('name', path.name)}",
                  trial=bool(meta.get("trial", True)), ai_label=str(meta.get("ai_label", "AI")),
                  embedding_model=meta.get("embedding_model"), fingerprint=fp,
                  description=str(meta.get("description", "")))


def bundle_from_pub_dialogue_outputs(outputs: Path, out: Path, *, name: Optional[str] = None,
                                     checkpoints: Optional[Path] = None,
                                     embedding_model: str = "text-embedding-3-large") -> Path:
    """Convert an ``outputs/`` folder of the earlier pub-dialogue code into a trial bundle.

    Uses extracted_{kind}s.csv (cluster_id, technology_meta, source_file, year),
    {benefit_}cluster_labels.json, {benefit_}mixture_weights.npy with
    {benefit_}mixture_lens_names.json, and cluster_crosscutting_{kind}.csv if
    present. Centroids are copied from ``checkpoints`` if given.
    """
    outputs = Path(outputs)
    frames, per_kind = [], {}
    for kind in KINDS:
        pre = "" if kind == "concern" else "benefit_"
        df = pd.read_csv(outputs / f"extracted_{kind}s.csv")
        tech = "technology_meta" if "technology_meta" in df else "technology"
        frames.append(pd.DataFrame({"kind": kind, "phrase": df[kind].astype(str),
                                    "cluster_id": df["cluster_id"].astype(int),
                                    "doc_id": df["source_file"].astype(str),
                                    "technology": df[tech].astype(str),
                                    "year": df["year"] if "year" in df else np.nan}))
        raw = json.loads((outputs / f"{pre}cluster_labels.json").read_text())
        K = len(raw)
        labels = []
        for k in range(K):
            v = raw[str(k)]
            labels.append((v.get("label", f"{kind} cluster {k}"), v.get("description", ""))
                          if isinstance(v, dict) else (str(v), ""))
        cc = outputs / f"cluster_crosscutting_{kind}.csv"
        cent = None
        if checkpoints is not None:
            cp = Path(checkpoints) / ("cluster_centroids.npy" if kind == "concern" else "cluster_centroids_benefit.npy")
            cent = np.load(cp) if cp.exists() else None
        per_kind[kind] = {
            "labels": labels,
            "lens_names": json.loads((outputs / f"{pre}mixture_lens_names.json").read_text()),
            "lens_weights": np.load(outputs / f"{pre}mixture_weights.npy"),
            "cross_cutting": (pd.read_csv(cc).sort_values("cluster_id")["cross_cutting"].astype(bool).tolist()
                              if cc.exists() else None),
            "centroids": cent,
        }
    phrases = pd.concat(frames, ignore_index=True)
    return write_bundle(out, phrases, per_kind, name=name or Path(out).name,
                        description=f"Converted from pub-dialogue outputs at {outputs}",
                        source="pub-dialogue outputs/", trial=True, ai_label="AI",
                        embedding_model=embedding_model)


def bundle_from_dods(pipe, out: Path, *, name: Optional[str] = None, trial: bool = True) -> Path:
    """Export Neil's dods stores as a bundle (e.g. to share without the whole clone).

    Keep ``trial=True`` unless this is the paper's final run.
    """
    from .dods import load_stores

    th = load_stores(pipe)
    frames, per_kind = [], {}
    for kind in KINDS:
        t = th[kind]
        frames.append(t.phrases.assign(kind=kind))
        per_kind[kind] = {"labels": [(t.labels[k], t.descriptions[k]) for k in range(t.n_clusters)],
                          "lens_names": t.lens_names, "lens_weights": t.lens_weights,
                          "cross_cutting": t.cross_cutting, "centroids": t.centroids}
    return write_bundle(out, pd.concat(frames, ignore_index=True), per_kind,
                        name=name or Path(out).name,
                        description=f"Exported from dods-pub-dialogue commit {pipe.commit[:10]}",
                        source=f"dods-pub-dialogue@{pipe.commit[:10]}", trial=trial,
                        ai_label=pipe.ai_label, embedding_model=pipe.embedding_model)


# ---------------------------------------------------------------------------
# Choosing a source
# ---------------------------------------------------------------------------

def load_themes(source: str, pipe=None, bundle: Optional[Path] = None) -> Themes:
    """Load the themes from ``source`` ('dods' or 'bundle')."""
    if source == "dods":
        if pipe is None:
            raise ValueError("source 'dods' needs the dods pipeline")
        from .dods import load_stores
        return load_stores(pipe)
    if source == "bundle":
        if bundle is None:
            raise ValueError("source 'bundle' needs themes.bundle in config.yml")
        th = read_bundle(bundle)
        if pipe is not None and th.embedding_model and th.embedding_model != pipe.embedding_model:
            raise ValueError(f"Bundle centroids are in {th.embedding_model} space but the pipeline "
                             f"embeds with {pipe.embedding_model}; remove the bundle's centroids_*.npy "
                             "so they are rebuilt.")
        return th
    raise ValueError(f"themes.source must be 'dods' or 'bundle', got {source!r}")


def report_embedding_cache_name(themes: Themes) -> str:
    """Cache file stem for this theme source's report-phrase embeddings."""
    h = hashlib.sha256(json.dumps(themes.fingerprint, sort_keys=True).encode()).hexdigest()[:10]
    return f"report_embeddings_{h}"


def ensure_report_embeddings(themes: Themes, pipe, run_dir: Path, *, embed: bool,
                             batch_size: int = 100, limiter=None) -> Themes:
    """Make sure every report phrase has an embedding in the pipeline's space.

    dods stores already carry them. For a bundle they are computed once
    (notebook 01, ``embed=True``) and cached under ``run_dir``; later notebooks
    (``embed=False``) read the cache and stop if anything is missing.
    Centroids are rebuilt from them if the bundle has none.
    """
    if all(themes[k].embeddings is not None for k in KINDS):
        return themes
    from .extract import EmbeddingCache, embed_texts

    cache = EmbeddingCache(Path(run_dir) / report_embedding_cache_name(themes))
    for kind in KINDS:
        texts = themes[kind].phrases["phrase"].astype(str).tolist()
        if embed:
            X = embed_texts(texts, cache, pipe, batch_size, limiter)
        else:
            if cache.missing(texts):
                raise RuntimeError("Report phrases of this themes bundle haven't been embedded: "
                                   "run notebook 01 with the same themes settings first.")
            X = cache.get(texts)
        attach_embeddings(themes[kind], X)
    return themes
