"""Load ``config.yml`` (and an optional, gitignored ``config.local.yml``).

Extraction and embedding settings are deliberately absent: they come from the
dods-pub-dialogue checkout (see ``dods.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    dods_repo: Path
    dods_index: str
    themes_source: str
    themes_bundle: Optional[Path]
    transcripts_path: Path
    results_dir: Path
    run_name: str
    countries: List[str]
    languages: List[str]
    sections: List[str]
    sample_per_country: Optional[int]
    sample_seed: int
    min_answer_words: int
    apply_dods_tech_filter: bool
    max_workers: int
    calls_per_minute: int
    embedding_batch_size: int
    pseudo_doc_size: int
    min_phrases_per_doc: int
    exclude_content_warnings: bool
    linked_model: str
    linked_temperature: Optional[float]
    linked_max_chars: int
    linked_report_chunks: int
    validation_sample: int
    n_bootstrap: int
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def run_dir(self) -> Path:
        return self.results_dir / self.run_name


def _resolve(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def load_config(path: str | Path | None = None) -> Config:
    path = _resolve(path or "config.yml")
    raw = yaml.safe_load(path.read_text()) or {}
    local = path.with_name("config.local.yml")
    if local.exists():
        raw.update(yaml.safe_load(local.read_text()) or {})
    return Config(
        dods_repo=_resolve(raw["dods_repo"]),
        dods_index=str(raw.get("dods_index", "pub-dialogue-v1")),
        themes_source=str((raw.get("themes") or {}).get("source", "dods")),
        themes_bundle=(_resolve((raw.get("themes") or {})["bundle"])
                       if (raw.get("themes") or {}).get("bundle") else None),
        transcripts_path=_resolve(raw["transcripts_path"]),
        results_dir=_resolve(raw.get("results_dir", "results")),
        run_name=str(raw.get("run_name", "pilot")),
        countries=list(raw.get("countries", ["GB"])),
        languages=list(raw.get("languages", ["en"])),
        sections=list(raw.get("sections", [])),
        sample_per_country=raw.get("sample_per_country"),
        sample_seed=int(raw.get("sample_seed", 42)),
        min_answer_words=int(raw.get("min_answer_words", 8)),
        apply_dods_tech_filter=bool(raw.get("apply_dods_tech_filter", False)),
        max_workers=int(raw.get("max_workers", 5)),
        calls_per_minute=int(raw.get("calls_per_minute", 450)),
        embedding_batch_size=int(raw.get("embedding_batch_size", 100)),
        pseudo_doc_size=int(raw.get("pseudo_doc_size", 50)),
        min_phrases_per_doc=int(raw.get("min_phrases_per_doc", 50)),
        exclude_content_warnings=bool(raw.get("exclude_content_warnings", True)),
        linked_model=str(raw.get("linked_model", "gpt-4o-mini")),
        linked_temperature=raw.get("linked_temperature", 0),
        linked_max_chars=int(raw.get("linked_max_chars", 14000)),
        linked_report_chunks=int(raw.get("linked_report_chunks", 0) or 0),
        validation_sample=int(raw.get("validation_sample", 60)),
        n_bootstrap=int(raw.get("n_bootstrap", 500)),
        raw=raw,
    )
