"""Document metadata (YAML front matter) for the football corpus.

Every generated document starts with a front matter block (type, competition, season, date, stage, teams,
players, aliases) so retrieval can be filtered on metadata. This module reads it, and makes sure the engine does
not index the block as text: if grounded-rag's loader does not understand front matter, the chunk made from it is
removed and the index is rebuilt from the clean chunks (the metadata is attached to every chunk's `meta`).
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def split_front_matter(text: str) -> tuple[dict, str]:
    """('---\\ntype: match\\n---\\n# Title...') -> ({'type': 'match'}, '# Title...')."""
    m = _FRONT_MATTER.match(text)
    if not m:
        return {}, text
    return yaml.safe_load(m.group(1)) or {}, text[m.end():]


def load_metadata(corpus_dir: str | Path) -> dict[str, dict]:
    """{document file name: metadata} for every Markdown document of the corpus."""
    out: dict[str, dict] = {}
    for path in sorted(Path(corpus_dir).glob("*.md")):
        meta, _ = split_front_matter(path.read_text(encoding="utf-8"))
        out[path.name] = meta
    return out


def _is_front_matter_chunk(chunk) -> bool:
    # grounded-rag prefixes every chunk with its heading path; text before the first heading gets the file name
    body = chunk.text.partition("\n")[2]
    return chunk.section == chunk.doc and body.lstrip().startswith("---")


def rebuild_index(rag, chunks: list) -> None:
    """Replace the pipeline's passages and rebuild its index and answerer with the same settings, in place."""
    from grounded_rag.embeddings import make_embedder
    from grounded_rag.llm import make_llm
    from grounded_rag.retriever import HybridRetriever

    rag.chunks = chunks
    r = rag.cfg["retrieval"]
    rag.retriever = HybridRetriever(rag.chunks, make_embedder(rag.cfg["embedder"]), r["mode"], r["rrf_k"])
    rag.llm = make_llm(rag.cfg["llm"], idf=rag.retriever.bm25.idf_map())


def attach_metadata(rag, metadata: dict[str, dict]) -> None:
    """Drop front-matter chunks (if the engine indexed them) and attach metadata to every chunk, in place."""
    dirty = any(_is_front_matter_chunk(c) for c in rag.chunks)
    for c in rag.chunks:
        if not getattr(c, "meta", None):
            c.meta = dict(metadata.get(c.doc, {}))
    if dirty:  # rebuild the index on the clean chunks, with the same settings
        rebuild_index(rag, [c for c in rag.chunks if not _is_front_matter_chunk(c)])
