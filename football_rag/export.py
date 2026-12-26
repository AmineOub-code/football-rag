"""Export the passages, metadata and analyzer rules for the in-browser demo, plus Python reference results.

The demo site forbids network requests (CSP connect-src 'none'), so the data ships as a script that sets a
global: window.FRAG_DATA. Chunks are produced by the Python chunker and shipped as-is, so chunking is identical
by construction; the JS file re-implements tokenisation, BM25, the extractive answer and the football analyzer.

Demo profile: the starting line-ups ("Titulaires") are left out of the browser index to keep the file small;
the Python reference results used by the JS tests are computed on exactly the same passages.

Size: frequent phrases are replaced by a 3-character code ("§" + 2 characters) and listed in `dict`; the page
expands them once at load time (plain string replacement, no eval). Compact chunk format:
chunk = [doc index, section suffix, body]; full text = section + "\\n" + body, where section = doc title
(+ " > " + suffix).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from grounded_rag.evaluation import load_dataset

from . import analyzer as A
from .meta import rebuild_index
from .pipeline import ROOT, build_pipeline
from .smart import SUBQUESTION, FootballRAG

REFERENCE_PATH = ROOT / "tests" / "fixtures" / "python_reference.json"
DEMO_EXCLUDED_SECTIONS = ("Titulaires",)
CODE_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
MARK = "§"
SUGGESTIONS = [
    "Combien de pions a planté Mbappé au Mondial ?",
    "Qui a marqué le plus de buts entre Mbappé et Messi au Mondial ?",
    "Ça a donné quoi, PSG contre l'OM le 17 avril 2022 ?",
    "Quel était le score à la pause de France - Maroc en demi-finale ?",
    "Qui a remplacé Giroud en finale du Mondial ?",
    "Les Bleus ont gagné combien de matchs à l'Euro ?",
    "Qui a été sacré champion d'Europe en 2024 ?",
    "Combien de buts attendus pour Kane à l'Euro ?",
    "Combien de buts Mbappé a-t-il marqués en Ligue 1 2023/2024 ?",
    "Quel est le salaire de Kylian Mbappé ?",
]


def demo_pipeline(cfg: dict | None = None):
    """The pipeline the browser demo reproduces: same corpus minus the excluded sections."""
    rag = build_pipeline(cfg)
    keep = [c for c in rag.chunks if not c.section.endswith(DEMO_EXCLUDED_SECTIONS)]
    rebuild_index(rag, keep)
    return rag


def phrase_dictionary(texts: list[str], max_words: int = 6, max_codes: int = len(CODE_CHARS) ** 2) -> list[str]:
    """Most profitable phrases (1 to max_words space-separated words), longest first."""
    counts: Counter = Counter()
    for text in texts:
        for line in text.split("\n"):
            words = line.split(" ")
            for n in range(1, max_words + 1):
                for i in range(len(words) - n + 1):
                    phrase = " ".join(words[i:i + n])
                    if len(phrase.encode()) > 5:
                        counts[phrase] += 1
    gain = sorted(((c * (len(p.encode()) - 4) - len(p.encode()), p) for p, c in counts.items() if c >= 3),
                  reverse=True)
    chosen = [p for g, p in gain[:max_codes] if g > 0]
    return sorted(chosen, key=lambda p: (-len(p), p))


def _encoder(phrases: list[str]):
    code = {p: MARK + CODE_CHARS[i // len(CODE_CHARS)] + CODE_CHARS[i % len(CODE_CHARS)]
            for i, p in enumerate(phrases)}
    pattern = re.compile("|".join(re.escape(p) for p in phrases)) if phrases else None
    return (lambda s: pattern.sub(lambda m: code[m.group()], s)) if pattern else (lambda s: s)


def decode(text: str, phrases: list[str]) -> str:
    n = len(CODE_CHARS)
    return re.sub(MARK + "(..)", lambda m: phrases[CODE_CHARS.index(m.group(1)[0]) * n
                                                      + CODE_CHARS.index(m.group(1)[1])], text)


def _analysis_dict(a: A.Analysis) -> dict:
    return {"canonical": a.canonical, "filters": a.filters(), "comparison": a.comparison}


def export_demo(cfg: dict, out: Path, dataset: Path, reference: Path = REFERENCE_PATH,
                extra_datasets: tuple[Path, ...] = ()) -> int:
    rag = demo_pipeline(cfg)
    smart = FootballRAG(rag)
    docs: list[str] = []
    titles: list[str] = []
    doc_index: dict[str, int] = {}
    chunks = []
    for c in rag.chunks:
        title = c.section.split(" > ")[0]
        if c.doc not in doc_index:
            doc_index[c.doc] = len(docs)
            docs.append(c.doc)
            titles.append(title)
        i = doc_index[c.doc]
        assert titles[i] == title, f"{c.doc}: several top-level titles"
        tail = c.section[len(title) + 3:] if c.section != title else ""
        section, sep, body = c.text.partition("\n")
        assert section == c.section and sep, f"unexpected chunk layout in {c.doc}"
        chunks.append([i, tail, body])
    assert not any(MARK in c[1] + c[2] for c in chunks) and not any(MARK in t for t in titles)

    # compact metadata per document: [type, competition index, date, stage, team indices, player indices]
    metas = {c.doc: c.meta for c in rag.chunks}
    comps, teams, names = list(A.COMPETITIONS), [], []

    def idx(table: list[str], value: str) -> int:
        if value not in table:
            table.append(value)
        return table.index(value)

    meta_rows = []
    for d in docs:
        m = metas.get(d) or {}
        meta_rows.append([m.get("type", ""), comps.index(m["competition"]) if m.get("competition") in comps else -1,
                          m.get("date") or "", m.get("stage") or "",
                          [idx(teams, t) for t in m.get("teams") or []],
                          [idx(names, p) for p in m.get("players") or []]])

    lex = smart.lexicon
    # rules in their exact order (ties are broken by rule order): a player rule is [pattern, name index] and
    # its pattern is "" when it is just the folded name; other rules are [pattern, kind, value]
    rules = []
    for pattern, kind, value in lex.export():
        if kind == "player":
            i = idx(names, value)
            rules.append(["" if pattern == A.fold(value).replace("’", "'").strip() else pattern, i])
        else:
            rules.append([pattern, kind, value])
    analyzer = {
        "rules": rules,
        "competitions": A.COMPETITIONS, "seasons": A.SEASONS, "months": A.MONTHS, "months_fr": A.MONTHS_FR,
        "comparison_cues": A.COMPARISON_CUES, "match_cues": A.MATCH_CUES, "metrics": A.METRICS,
        "ranking": {"scorers": A.SCORER_RANKING_CUES, "others": A.OTHER_RANKING_CUES,
                    "limits": A.SCORER_RANKING_LIMITS},
        "opponent_cues": A.OPPONENT_CUES,
        "scorer_cues": A.SCORER_CUES, "focus_before": list(A.FOCUS_BEFORE),
        "subquestions": {f"{k}|{m}": v for (k, m), v in SUBQUESTION.items()},
        "regex": {"date_long": A._DATE_LONG, "date_num": A._DATE_NUM, "date_iso": A._DATE_ISO,
                  "season": A._SEASON, "year": A._YEAR},
        "covered_years": ["2021", "2022", "2023", "2024"],
    }

    phrases = phrase_dictionary([c[2] for c in chunks] + [c[1] for c in chunks] + titles)
    enc = _encoder(phrases)
    data = {
        "version": 2,
        "source": "StatsBomb Open Data (https://github.com/statsbomb/open-data)",
        "params": {"k1": rag.retriever.bm25.k1, "b": rag.retriever.bm25.b, "top_k": cfg["retrieval"]["top_k"],
                   "min_coverage": cfg["llm"]["min_coverage"], "max_sentences": 2},
        "dict": phrases, "docs": docs, "titles": [enc(t) for t in titles],
        "chunks": [[c[0], enc(c[1]), enc(c[2])] for c in chunks],
        "meta": meta_rows, "comps": comps, "teams": teams, "names": names, "analyzer": analyzer,
        "suggestions": SUGGESTIONS,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    js = ("/* Football RAG: passages, metadata and analyzer rules for the in-browser demo. Generated by "
          "`football-rag export-demo`. Data: StatsBomb Open Data. */\nwindow.FRAG_DATA = "
          + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    out.write_text(js, encoding="utf-8")

    # reference results for tests/js: the same questions through the Python pipeline, raw engine and analyzer
    pos = {c.id: n for n, c in enumerate(rag.chunks)}
    ref = []
    seen: set[str] = set()
    for path in (dataset, *extra_datasets):
        for d in load_dataset(path):
            if d["question"] in seen:
                continue
            seen.add(d["question"])
            raw_hits = rag.retrieve(d["question"])
            raw = rag.ask(d["question"])
            a = smart.analyze(d["question"])
            s_hits = smart.retrieve(d["question"])
            s_ans = smart.ask(d["question"])
            ref.append({"id": d["id"], "question": d["question"], "type": d.get("category", d["type"]),
                        "top": [pos[h.chunk.id] for h in raw_hits], "status": raw.status, "answer": raw.answer,
                        "analysis": _analysis_dict(a), "smart_top": [pos[h.chunk.id] for h in s_hits],
                        "smart_status": s_ans.status, "smart_answer": s_ans.answer})
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(json.dumps(ref, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return len(js.encode("utf-8"))
