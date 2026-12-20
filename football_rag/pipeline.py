"""Football RAG pipeline: the generic engine is Amine's grounded-rag; this module only sets the football config.

Default = fully offline and deterministic: BM25 retrieval + extractive answer (sentences copied verbatim from the
retrieved passages, with citations) + refusal when the question's key words are not covered. The same logic is
ported to JavaScript for the in-browser demo (demo/football-rag.js), so BM25 is the default retrieval mode.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml
from grounded_rag.pipeline import RAGPipeline

from .meta import attach_metadata, load_metadata

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
EVAL_PATH = ROOT / "data" / "eval" / "qa.jsonl"

DEFAULT_CONFIG: dict = {
    "corpus": str(CORPUS_DIR),
    "chunking": {"max_words": 220, "overlap": 40},
    "retrieval": {"mode": "bm25", "top_k": 5, "rrf_k": 60},
    "embedder": {"kind": "hashing"},
    "llm": {"kind": "extractive", "min_coverage": 0.5},
}


def load_config(path: str | Path | None = None, **overrides) -> dict:
    """Default config, optionally merged with a YAML file (same keys as grounded-rag) and keyword overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        for k, v in (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).items():
            cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    for section, values in overrides.items():
        if values:
            cfg[section] = {**cfg.get(section, {}), **values}
    corpus = Path(cfg["corpus"])
    if not corpus.is_absolute() and not corpus.exists():
        cfg["corpus"] = str(ROOT / corpus)  # relative to the repo, whatever the working directory
    return cfg


def build_pipeline(config: dict | None = None) -> RAGPipeline:
    """grounded-rag pipeline on the football corpus; chunks carry the document metadata (front matter)."""
    cfg = config or load_config()
    rag = RAGPipeline(cfg)
    attach_metadata(rag, load_metadata(cfg["corpus"]))
    return rag
