"""Domain layer around the grounded-rag engine: analyze the question, retrieve with metadata filters, answer.

    question --analyze--> rewrite in corpus vocabulary + filters (competition, teams, players, date, stage)
             --BM25 on the rewrite, restricted to compatible documents (doc type preferred)--> passages
             --grounded-rag extractive answer (verbatim quotes + citations, or refusal)--> answer

Comparisons between players or teams ("Qui a marqué le plus entre Mbappé et Messi au Mondial ?") are decomposed
into one sub-question per entity; the answer quotes one sourced sentence per entity. Questions about competitions
or seasons that the corpus does not cover are refused before retrieval.
The engine itself (tokeniser, BM25, extractive answerer, citation check) is grounded-rag, unchanged.
"""
from __future__ import annotations

import re
from dataclasses import replace

from grounded_rag.generator import Answer, Citation, generate
from grounded_rag.retriever import Hit

from .analyzer import Analysis, Lexicon, analyze, default_lexicon, fold

SUBQUESTION = {
    ("player", "buts"): "Combien de buts a marqué {e}{c} ?",
    ("player", "xg"): "Quel est le total d'xG de {e}{c} ?",
    ("player", "passes"): "Combien de passes décisives a délivré {e}{c} ?",
    ("player", "tirs"): "Combien de tirs pour {e}{c} ?",
    ("player", "matchs"): "Combien de matchs a joué {e}{c} ?",
    ("player", "victoires"): "Combien de buts a marqué {e}{c} ?",
    ("player", "encaisses"): "Combien de buts a marqué {e}{c} ?",
    ("team", "buts"): "Combien de buts a marqué {e}{c} ?",
    ("team", "xg"): "Combien d'xG a créé {e}{c} ?",
    ("team", "victoires"): "Quel est le bilan de {e}{c} ?",
    ("team", "encaisses"): "Combien de buts a encaissé {e}{c} ?",
    ("team", "matchs"): "Quel est le bilan de {e}{c} ?",
    ("team", "passes"): "Combien de buts a marqué {e}{c} ?",
    ("team", "tirs"): "Combien d'xG a créé {e}{c} ?",
}


def compatible(meta: dict, a: Analysis) -> bool:
    """Hard metadata constraints: a passage that contradicts the question is never returned."""
    if not meta:
        return True
    t = meta.get("type")
    if a.competitions and meta.get("competition") not in a.competitions:
        return False
    if a.date and (t != "match" or meta.get("date") != a.date):
        return False
    if a.stage and t == "match" and meta.get("stage") != a.stage:
        return False
    teams = set(meta.get("teams") or [])
    if a.teams and not a.comparison:
        if t == "match" and not set(a.teams[:2]) <= teams:
            return False
        if t in ("team", "player") and not teams & set(a.teams):
            return False
    if a.players:
        names = set(meta.get("players") or [])
        if t == "player" and not names & set(a.players):
            return False
        if t == "match" and not names & set(a.players):
            return False
    return True


RANKING_SECTION = "Meilleurs buteurs"


def is_ranking(section: str, meta: dict, a: Analysis) -> bool:
    return meta.get("type") == a.doc_type and section.split(" > ")[-1].startswith(RANKING_SECTION)


def leaders(text: str) -> list[str]:
    """Lines of a "Meilleurs buteurs" passage that answer "who is first": every player tied for first place.

    A team list is a single line and is quoted whole."""
    lines = [ln for ln in text.split("\n")[1:] if ln.strip()]
    goals = [re.search(r" : ([0-9]+) buts? ", ln) for ln in lines]
    if not lines or not all(goals):
        return lines[:1]
    return [ln for ln, g in zip(lines, goals, strict=True) if g.group(1) == goals[0].group(1)]


def _hard(a: Analysis) -> bool:
    """Filters precise enough that an empty result means 'not in the corpus' (refuse) rather than 'relax'."""
    return bool(a.date or a.competitions or len(a.teams) >= 2 or a.players)


def focus(hits: list[Hit], a: Analysis) -> list[Hit]:
    """Scorer question about one of two teams: drop the lines that credit a goal to the other team.

    The quotes stay verbatim (lines are removed, never edited), so citations still match the corpus.
    """
    if not a.focus_team:
        return hits
    others = [fold(f"pour {t}") for t in a.teams if t != a.focus_team]
    out = []
    for h in hits:
        head, _, body = h.chunk.text.partition("\n")
        kept = [ln for ln in body.split("\n") if not any(o in fold(ln) for o in others)]
        if len(kept) != len(body.split("\n")):
            h = replace(h, chunk=replace(h.chunk, text=head + "\n" + "\n".join(kept)))
        out.append(h)
    return out


class FootballRAG:
    def __init__(self, rag, lexicon: Lexicon | None = None):
        self.rag = rag
        self.lexicon = lexicon or default_lexicon()
        self.top_k = rag.cfg["retrieval"]["top_k"]

    def analyze(self, question: str) -> Analysis:
        return analyze(question, self.lexicon)

    def _rank(self, a: Analysis, k: int) -> list[Hit]:
        scores = self.rag.retriever.bm25.scores(a.canonical)
        chunks = self.rag.chunks
        ranked = []
        for i, c in enumerate(chunks):
            s = float(scores[i])
            if s <= 0 or not compatible(c.meta, a):
                continue
            if a.ranking and not is_ranking(c.section, c.meta, a):
                continue
            # passages of the document type the question is about come first, then the others
            preferred = 0 if (a.doc_type and c.meta.get("type") == a.doc_type) else 1
            ranked.append((preferred, -s, i))
        if not ranked and not _hard(a):  # nothing compatible: fall back to the unfiltered ranking
            ranked = [(1, -float(scores[i]), i) for i in range(len(chunks)) if scores[i] > 0]
        ranked.sort()  # deterministic tie-break on the passage index (same order in the JS port)
        return [Hit(chunks[i], -s, -s, 0.0) for _, s, i in ranked[:k]]

    def retrieve(self, question: str, k: int | None = None) -> list[Hit]:
        a = self.analyze(question)
        if a.out_of_scope:
            return []
        if a.comparison:
            hits: list[Hit] = []
            for sub in self.subquestions(a):
                hits += self._rank(self.analyze(sub), 1)
            return hits
        return self._rank(a, k or self.top_k)

    def subquestions(self, a: Analysis) -> list[str]:
        kind, metric = a.comparison["kind"], a.comparison["metric"]
        tpl = SUBQUESTION.get((kind, metric), SUBQUESTION[(kind, "buts")])
        comp = f" en {a.competitions[0]}" if len(a.competitions) == 1 else ""
        return [tpl.format(e=e, c=comp) for e in a.comparison["entities"]]

    def ask(self, question: str) -> Answer:
        a = self.analyze(question)
        if a.out_of_scope:
            return Answer(question, "refused", f"Hors du corpus : {a.out_of_scope}.")
        if a.comparison:
            parts = [self.ask(sub) for sub in self.subquestions(a)]
            if all(p.status == "grounded" for p in parts):
                return Answer(question, "grounded", " ".join(p.answer for p in parts),
                              [c for p in parts for c in p.citations])
            return Answer(question, "refused", "Une des comparaisons n'est pas couverte par le corpus.")
        if a.ranking:
            return self._ask_ranking(question, a)
        return generate(a.canonical, focus(self._rank(a, self.top_k), a), self.rag.llm)

    def _ask_ranking(self, question: str, a: Analysis) -> Answer:
        hits = self._rank(a, 1)
        if not hits:
            return Answer(question, "refused", "Aucun classement des buteurs pour cette question.")
        c = hits[0].chunk
        quotes = leaders(c.text)
        return Answer(question, "grounded", " ".join(quotes),
                      [Citation(c.doc, c.section, q, c.id, c.page, 1) for q in quotes], hits=hits)
