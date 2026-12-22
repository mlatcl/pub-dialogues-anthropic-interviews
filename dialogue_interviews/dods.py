"""Read settings and stores from a local checkout of mlatcl/dods-pub-dialogue.

Nothing about the report pipeline is copied into this repo. Extraction
arguments, the embedding model and the stores are all read from Neil's
checkout. If he changes a prompt or a parameter, the interviews follow it.

* **Extraction**: the ``llm_extract_phrases`` calls declared in
  ``02_extract.md`` (front matter), with arguments resolved from
  ``_data/02_extract/parameters.yml`` and ``_data/corpus/constants.yml``, the
  same way the stage resolves them.
* **Embedding**: ``embedding_model`` and ``l2_normalise`` from
  ``_data/02_embed/parameters.yml``.
* **Stores**: ``_data/corpus/records.parquet`` (phrases + embeddings),
  ``codebook.parquet`` (centroids, labels, cluster ids), ``lenses.yml`` (lens
  names + soft weights) and ``document_distance.yml`` (report EMD).
* **Distances**: ``analysis.emd`` from the checkout (EMD, MDS, PERMANOVA), so
  interview distances use the identical implementation.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
import yaml

KINDS = ("concern", "benefit")

# vongole's llm_extract_phrases truncates input text to this many characters
# internally (phrases.py: ``text=str(text)[:4000]``), whatever char cap the
# stage passes. Interview sections are split to fit, so nothing is cut.
# tests/test_dods.py checks this still holds for the installed vongole.
VONGOLE_TEXT_CAP = 4000


# ---------------------------------------------------------------------------
# Small readers
# ---------------------------------------------------------------------------

def front_matter(path: Path) -> dict:
    """YAML front matter of a referia stage page (between the first two '---')."""
    text = Path(path).read_text()
    if not text.startswith("---"):
        raise ValueError(f"{path} has no front matter")
    end = text.find("\n---", 3)
    return yaml.safe_load(text[3:end]) or {}


def select_row(path: Path, index: str, key: str = "index") -> dict:
    """The row of a lynguine YAML store (a list of dicts) whose ``key`` == ``index``."""
    rows = yaml.safe_load(Path(path).read_text())
    if isinstance(rows, dict):
        rows = [rows]
    for r in rows or []:
        if str(r.get(key)) == str(index):
            return r
    raise KeyError(f"No row with {key}={index!r} in {path}")


def _find_computes(node: Any, function: str) -> List[dict]:
    out = []
    if isinstance(node, dict):
        if node.get("function") == function:
            out.append(node)
        for v in node.values():
            out.extend(_find_computes(v, function))
    elif isinstance(node, list):
        for v in node:
            out.extend(_find_computes(v, function))
    return out


def _git_commit(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Pipeline settings
# ---------------------------------------------------------------------------

@dataclass
class ExtractCall:
    """How the 02_extract stage calls ``llm_extract_phrases`` for one kind."""
    kind: str
    row_args: Dict[str, str]          # function argument -> field name
    args: Dict[str, Any]              # literal arguments

    # Fields that come from the unit (chunk) row rather than the parameter stores.
    ROW_FIELDS = ("text", "unit_id", "doc_id", "filename", "technology", "year")

    def kwargs(self, row: Mapping[str, Any], params: Mapping[str, Any],
               constants: Mapping[str, Any]) -> Dict[str, Any]:
        """Resolve arguments as the stage does: row field, else parameter, else constant."""
        out = dict(self.args)
        for arg, fieldname in self.row_args.items():
            if fieldname in self.ROW_FIELDS:
                out[arg] = row.get(fieldname)
            elif fieldname in params:
                out[arg] = params[fieldname]
            elif fieldname in constants:
                out[arg] = constants[fieldname]
            else:
                raise KeyError(f"02_extract argument {arg!r} refers to {fieldname!r}, which is "
                               "neither a row field, a parameter nor a constant")
        return out


@dataclass
class DodsPipeline:
    root: Path
    index: str
    params_extract: dict
    params_embed: dict
    params_fingerprint: dict
    constants: dict
    extract_calls: Dict[str, ExtractCall]
    commit: str

    @property
    def corpus(self) -> Path:
        return self.root / "_data" / "corpus"

    @property
    def embedding_model(self) -> str:
        return str(self.params_embed.get("embedding_model") or self.constants.get("embedding_model"))

    @property
    def l2_normalise(self) -> bool:
        v = self.params_embed.get("l2_normalise", True)
        return str(v).lower() not in {"false", "0", "no", "off"}

    @property
    def ai_label(self) -> str:
        return str(self.params_fingerprint.get("ai_label", "AI"))

    @property
    def tech_words(self) -> List[str]:
        return list(self.params_extract.get("tech_words") or [])

    def extract_kwargs(self, kind: str, row: Mapping[str, Any]) -> Dict[str, Any]:
        return self.extract_calls[kind].kwargs(row, self.params_extract, self.constants)

    def settings_summary(self) -> Dict[str, Any]:
        """What extraction and embedding will actually use (for the manifest and checks)."""
        demo = {"text": "<<chunk>>", "unit_id": "u", "doc_id": "d", "filename": "f",
                "technology": "t", "year": 0}
        ex = {}
        for kind in KINDS:
            call = self.extract_calls[kind]
            from_row = {a for a, f in call.row_args.items() if f in ExtractCall.ROW_FIELDS}
            kw = self.extract_kwargs(kind, demo)
            ex[kind] = {k: v for k, v in kw.items() if k not in from_row}
        return {"dods_commit": self.commit, "index": self.index, "extract": ex,
                "embedding_model": self.embedding_model, "l2_normalise": self.l2_normalise}

    def settings_hash(self) -> str:
        blob = json.dumps(self.settings_summary()["extract"], sort_keys=True, default=str)
        blob += self.embedding_model + str(self.l2_normalise)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def import_emd(self):
        """Neil's ``analysis.emd`` module, imported from the checkout."""
        root = str(self.root)
        if root not in sys.path:
            sys.path.insert(0, root)
        mod = importlib.import_module("analysis.emd")
        if not str(Path(mod.__file__).resolve()).startswith(str(self.root.resolve())):
            raise ImportError(f"'analysis' resolved to {mod.__file__}, not the dods checkout")
        return mod


def load_pipeline(root: str | Path, index: str = "pub-dialogue-v1") -> DodsPipeline:
    root = Path(root).expanduser().resolve()
    if not (root / "02_extract.md").exists():
        raise FileNotFoundError(f"{root} doesn't look like a dods-pub-dialogue checkout "
                                "(no 02_extract.md)")
    d = root / "_data"
    params_extract = select_row(d / "02_extract" / "parameters.yml", index)
    params_embed = select_row(d / "02_embed" / "parameters.yml", index)
    fp_path = d / "07_fingerprint" / "parameters.yml"
    params_fp = select_row(fp_path, index) if fp_path.exists() else {}
    constants = select_row(d / "corpus" / "constants.yml", index)

    for bad in ("pca_dim",):
        if bad in params_embed and params_embed[bad] not in (None, "", "null"):
            raise NotImplementedError(f"02_embed sets {bad}; interview embeddings would need the "
                                      "same reduction. Update dialogue_interviews.embed first.")

    calls: Dict[str, ExtractCall] = {}
    for c in _find_computes(front_matter(root / "02_extract.md"), "llm_extract_phrases"):
        kinds = (c.get("args") or {}).get("kinds") or []
        kinds = [kinds] if isinstance(kinds, str) else list(kinds)
        if len(kinds) != 1:
            continue
        k = kinds[0]
        if k in calls:
            continue  # the same compute is reused by several buttons (YAML anchors)
        calls[k] = ExtractCall(kind=k, row_args=dict(c.get("row_args") or {}),
                               args={a: v for a, v in (c.get("args") or {}).items()})
    missing = [k for k in KINDS if k not in calls]
    if missing:
        raise ValueError(f"No llm_extract_phrases call for {missing} in 02_extract.md")

    return DodsPipeline(root, index, params_extract, params_embed, params_fp, constants,
                        calls, _git_commit(root))


# ---------------------------------------------------------------------------
# Stores
# ---------------------------------------------------------------------------

def _one_row(obj: Any, name: Optional[str] = None) -> Mapping[str, Any]:
    """First (or named) row of a store loaded as a DataFrame or YAML list/dict."""
    if isinstance(obj, pd.DataFrame):
        df = obj
        if name is not None and "Name" in df.columns:
            df = df[df["Name"].astype(str) == name] if (df["Name"].astype(str) == name).any() else df
        elif name is not None and name in df.index.astype(str):
            return df.loc[name].to_dict()
        return df.iloc[0].to_dict()
    if isinstance(obj, list):
        if name is not None:
            for r in obj:
                if isinstance(r, dict) and str(r.get("Name")) == name:
                    return r
        return obj[0]
    if isinstance(obj, dict):
        if name is not None and name in obj and isinstance(obj[name], dict):
            return obj[name]
        return obj
    raise TypeError(f"Unexpected store shape: {type(obj)}")


def _arr(v: Any, dtype=float) -> np.ndarray:
    if isinstance(v, str):
        v = json.loads(v)
    if isinstance(v, np.ndarray) and v.dtype == object:
        v = [np.asarray(x, dtype=dtype) for x in v]
        return np.vstack(v) if len(v) and np.ndim(v[0]) == 1 else np.asarray(v, dtype=dtype)
    return np.asarray(v, dtype=dtype)


def _list(v: Any) -> list:
    if isinstance(v, str):
        try:
            return list(json.loads(v))
        except json.JSONDecodeError:
            return [v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    return list(v) if v is not None else []


def _labels(v: Any, k: int, kind: str) -> tuple[Dict[int, str], Dict[int, str]]:
    items = _list(v)
    labels, desc = {}, {}
    for i in range(k):
        item = items[i] if i < len(items) else None
        if isinstance(item, dict):
            labels[i] = str(item.get("label") or f"{kind} cluster {i}")
            desc[i] = str(item.get("description") or "")
        else:
            labels[i] = str(item) if item is not None else f"{kind} cluster {i}"
            desc[i] = ""
    return labels, desc


STORE_FILES = ("records.parquet", "codebook.parquet", "lenses.yml", "document_distance.yml",
               "shared_structure.yml")


def load_stores(pipe: DodsPipeline, name: str = "corpus"):
    """Load the report run's stores from ``_data/corpus/``.

    Needs 02_embed (records), 03_cluster (codebook) and 04_grain (lenses) to
    have been saved. 06_distance (document_distance.yml) is optional; without
    it the report distances are computed here from the same inputs.
    Returns a ``themes.Themes`` (source "dods", not a trial).
    """
    from .themes import KindThemes, Themes, l2, member_means

    c = pipe.corpus
    missing = [f for f in STORE_FILES[:3] if not (c / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing stores in {c}: {missing}. Run those stages of "
                                "dods-pub-dialogue and Save first.")
    rec = _one_row(pd.read_parquet(c / "records.parquet"), name)
    cb = _one_row(pd.read_parquet(c / "codebook.parquet"))
    lz = _one_row(yaml.safe_load((c / "lenses.yml").read_text()))
    dist_path = c / "document_distance.yml"
    dist = _one_row(yaml.safe_load(dist_path.read_text())) if dist_path.exists() else None
    sh_path = c / "shared_structure.yml"
    shared = _one_row(yaml.safe_load(sh_path.read_text())) if sh_path.exists() else None

    phrases = pd.DataFrame({
        "phrase": _list(rec["phrases"]),
        "kind": [str(k).lower() for k in _list(rec["kinds"])],
        "doc_id": [str(d) for d in _list(rec["doc_ids"])],
        "technology": [str(t) for t in _list(rec["technologies"])],
        "year": _list(rec["years"]),
        "phrase_id": _list(rec.get("phrase_ids", list(range(len(_list(rec["phrases"])))))),
    })
    emb = _arr(rec["embeddings"])
    cluster_ids = np.asarray(_list(cb["cluster_ids"]), dtype=int)
    if not (len(phrases) == len(emb) == len(cluster_ids)):
        raise ValueError(f"records ({len(phrases)} phrases, {len(emb)} embeddings) and codebook "
                         f"({len(cluster_ids)} cluster ids) don't line up: re-run 03_cluster on "
                         "the current records")
    phrases["cluster_id"] = cluster_ids

    roster = pd.DataFrame(dist["doc_roster"]) if dist is not None else None
    kinds = {}
    for kind in KINDS:
        m = (phrases["kind"] == kind).to_numpy()
        cent = _arr(cb[f"{kind}_centroids"])
        K = cent.shape[0]
        ids = cluster_ids[m]
        raw = member_means(emb[m], ids, K, fallback=cent)
        labels, desc = _labels(cb.get(f"{kind}_labels"), K, kind)
        W = _arr(lz[f"{kind}_soft_weights"])
        names = [str(n) for n in _list(lz[f"{kind}_lens_names"])]
        if W.shape != (K, len(names)):
            raise ValueError(f"{kind} soft weights {W.shape} don't match {K} clusters x "
                             f"{len(names)} lenses")
        cc = (shared.get(f"{kind}_shared") or {}).get("cross_cutting") if shared is not None else None
        kinds[kind] = KindThemes(
            kind=kind, phrases=phrases[m].reset_index(drop=True), labels=labels, descriptions=desc,
            lens_names=names, lens_weights=W, embeddings=emb[m], centroids=l2(cent),
            centroids_raw=raw, cross_cutting=np.asarray(cc, bool) if cc is not None else None,
            emd_matrix=_arr(dist[f"{kind}_emd_matrix"]) if dist is not None else None,
            roster=roster)

    fp = {"dods_commit": pipe.commit}
    fp.update({f: _sha(c / f) for f in STORE_FILES if (c / f).exists()})
    return Themes(kinds["concern"], kinds["benefit"], source="dods", trial=False,
                  ai_label=pipe.ai_label, embedding_model=pipe.embedding_model, fingerprint=fp,
                  description=f"dods-pub-dialogue stores at commit {pipe.commit[:10]}")
