"""French football query analyzer: metadata filters, alias resolution and query rewriting.

The lexical engine (BM25 + extractive answer) only matches words that appear in the corpus. People do not ask
"Combien de buts Kylian Mbappé a-t-il marqués en Coupe du monde 2022 ?" but "Mbappé, combien de pions au
Mondial ?". This module bridges the gap with domain knowledge, without any model:

- entities: players (full name, StatsBomb name, unambiguous last name), teams (corpus name, nicknames such as
  "les Bleus", "PSG", "OM", English names) and competitions ("Mondial", "Euro", "Ligue 1 21/22") are resolved to
  the exact names used in the corpus;
- metadata filters (competition, season, teams, players, date, stage, document type) restrict retrieval to the
  documents that can contain the answer (see football_rag.smart);
- vocabulary: slang and synonyms are rewritten into the corpus vocabulary ("pions" -> "buts", "planté" ->
  "marqué", "buts attendus" -> "xG", "a remplacé" -> "remplace");
- scope: competitions and seasons that the corpus does not cover (Ligue des champions, Mondial 2018, Ligue 1
  2023/2024...) are detected, so the system refuses instead of answering about the wrong season.

Matching works on accent-folded, lower-case text with word boundaries; the longest match wins. The same rules are
exported to the browser demo (football_rag.export) and applied by an identical JavaScript port.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTITIES_PATH = ROOT / "data" / "entities.json"

COMPETITIONS = ["Ligue 1 2021/2022", "Ligue 1 2022/2023", "Coupe du monde 2022", "Euro 2024"]
SEASONS = {"2021/2022": "Ligue 1 2021/2022", "2022/2023": "Ligue 1 2022/2023"}
MONTHS = ["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout", "septembre", "octobre",
          "novembre", "decembre"]
MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
             "novembre", "décembre"]

# generic competition words (no year): resolved to the only edition in the corpus
COMP_GENERIC = {
    "coupe du monde": "Coupe du monde 2022", "mondial": "Coupe du monde 2022", "world cup": "Coupe du monde 2022",
    "cdm": "Coupe du monde 2022", "qatar 2022": "Coupe du monde 2022", "au qatar": "Coupe du monde 2022",
    "mondial au qatar": "Coupe du monde 2022", "euro": "Euro 2024", "euro en allemagne": "Euro 2024",
    "championnat d'europe": "Euro 2024", "championnat d europe": "Euro 2024",
}
# stage words -> stage label used in the corpus metadata and headings
STAGES = [
    ("petite finale", "Match pour la troisième place"),
    ("match pour la troisieme place", "Match pour la troisième place"),
    ("troisieme place", "Match pour la troisième place"), ("3e place", "Match pour la troisième place"),
    ("demi-finales", "Demi-finales"), ("demi-finale", "Demi-finales"), ("demi finale", "Demi-finales"),
    ("demies", "Demi-finales"), ("demie", "Demi-finales"),
    ("quarts de finale", "Quarts de finale"), ("quart de finale", "Quarts de finale"), ("quarts", "Quarts de finale"),
    ("huitiemes de finale", "Huitièmes de finale"), ("huitieme de finale", "Huitièmes de finale"),
    ("huitiemes", "Huitièmes de finale"), ("phase de groupes", "Phase de groupes"),
    ("phase de poules", "Phase de groupes"),
    ("finale", "Finale"),
]
# slang / synonyms -> corpus vocabulary (folded pattern, replacement written as in the corpus)
SYNONYMS = [
    ("buts attendus", "xG"), ("expected goals", "xG"), ("expected goal", "xG"),
    ("pions", "buts"), ("pion", "but"), ("realisations", "buts"), ("goals", "buts"), ("caramels", "buts"),
    ("a plante", "a marqué"), ("a inscrit", "a marqué"), ("a score", "a marqué"), ("a claque", "a marqué"),
    ("a mis", "a marqué"), ("a enfile", "a marqué"), ("a empile", "a marqué"), ("a signe", "a marqué"),
    ("plante", "marqué"), ("inscrits", "marqués"), ("claques", "marqués"),
    ("frappes cadrees", "tirs cadrés"), ("frappes", "tirs"), ("frappe", "tir"),
    ("passes decisives", "passes décisives"), ("passes de", "passes décisives"), ("assists", "passes décisives"),
    ("offrandes", "passes décisives"), ("caviars", "passes décisives"),
    ("rencontre", "match"), ("affiche", "match"), ("partie", "match"),
    ("match avec le plus de buts", "match le plus prolifique"),
    ("match ou il y a eu le plus de buts", "match le plus prolifique"),
    ("quel pays", "qui"), ("quelle equipe", "qui"), ("quelle selection", "qui"), ("quelle nation", "qui"),
    ("resultat", "score"), ("a donne quoi", "score final"), ("s'est termine", "score final"),
    ("s est termine", "score final"), ("s'est terminee", "score final"), ("s est terminee", "score final"),
    ("a la pause", "à la mi-temps"), ("a la mi-temps", "à la mi-temps"),
    ("est entre a la place de", "remplace"), ("est entre pour", "remplace"), ("a remplace", "remplace"),
    ("a pris la place de", "remplace"),
    ("expulse", "carton rouge"), ("averti", "carton jaune"),
    ("onze de depart", "titulaires"), ("compo", "titulaires"),
    ("sacre champion du monde", "remporté la Coupe du monde 2022"),
    ("sacre champion d'europe", "remporté l'Euro 2024"), ("champion du monde", "remporté la Coupe du monde 2022"),
    ("champion d'europe", "remporté l'Euro 2024"), ("a gagne", "a remporté"), ("ont gagne", "a remporté"),
    ("a triomphe", "a remporté"),
    ("gagnes", "gagné"), ("gagnees", "gagné"), ("victorieux", "victoires"),
    # "date" never occurs in the corpus (dates are written out): the question word is dropped, not matched
    ("a quelle date", ""), ("quelle date", ""), ("quel jour", ""), ("en quelle annee", ""),
    ("jouee", "joué"), ("jouees", "joué"), ("c'etait combien", "score final"), ("c etait combien", "score final"),
    ("ca a fini comment", "score final"), ("ont ete marques", "comptent"), ("ont ete inscrits", "comptent"),
]
# attributes that the corpus never contains (it only has match events): the question is out of scope
OUT_OF_SCOPE_TOPICS = [
    "salaire", "salaires", "capacite", "transfert", "prix", "age", "entraineur", "entraine", "coach",
    "selectionneur", "classement fifa", "spectateurs", "affluence", "meteo", "abonnes", "contrat", "blessure",
    "blesse", "taille", "poids", "nationalite", "ne en", "agent", "sponsor", "maillot", "billet", "billets",
]
# out of scope: competitions and editions the corpus does not cover
OUT_OF_SCOPE = [
    "ligue des champions", "champions league", "ldc", "premier league", "la liga", "liga", "serie a", "bundesliga",
    "coupe de france", "europa league", "conference league", "ballon d'or", "ballon d or", "coupe de la ligue",
    "trophee des champions", "mls", "copa america", "coupe d'afrique", "can 2024", "nations league",
    "ligue des nations",
]
COMPARISON_CUES = ["le plus", "le moins", "plus de", "moins de", "davantage", "mieux", "compar", "versus", "vs",
                   "ou bien", "entre"]
# rankings ("Qui est le meilleur buteur ?"): the corpus only ranks goal scorers, per competition or per team. Any other
# ranking is refused: BM25 would return one entity that shares the words of the question, with a true but
# irrelevant sentence.
SCORER_RANKING_CUES = ["meilleur buteur", "meilleurs buteurs", "meilleure buteuse", "top buteur", "top buteurs",
                       "top scorer", "classement des buteurs", "soulier d'or", "plus de buts",
                       "plus grand nombre de buts", "plus marque"]
OTHER_RANKING_CUES = ["meilleur", "meilleure", "meilleurs", "meilleures", "pire", "pires", "le plus de", "le plus d",
                      "le plus grand nombre", "le plus souvent", "le moins de", "le moins d", "le moins souvent",
                      "le plus marque", "le moins marque", "le plus tire", "classement"]
# what the scorer lists do not cover: only part of the goals, or a ranking of something else than players
SCORER_RANKING_LIMITS = ["penalty", "penaltys", "penalties", "tete", "contre son camp", "csc", "coup franc",
                         "coups francs", "pied", "minute", "minutes", "mi-temps", "remplacant", "remplacants", "equipe",
                         "equipes", "selection", "selections", "nation", "pays", "encaisse", "encaisses", "match",
                         "matchs", "xg", "moins de buts", "passeur", "gardien", "defenseur", "jeune"]
OPPONENT_CUES = ["contre qui", "face a qui", "quel adversaire", "quelle equipe"]
MATCH_CUES = ["match", "rencontre", "affiche", "score", "mi-temps", "remplace", "carton", "titulaires", "minute",
              "date", "contre", "face a"]
SCORER_CUES = ["marque", "buteur", "buteurs", "but de", "le but", "scor"]
FOCUS_BEFORE = ("pour ", "pour les ", "pour la ", "pour le ", "pour l'", "but de ", "but du ", "but des ",
                "buts de ", "buts du ", "buts des ", "but de la ", "but de l'", "buts de la ", "buts de l'")
METRICS = [("xg", "xg"), ("passes decisives", "passes"), ("passe", "passes"), ("tir", "tirs"),
           ("victoire", "victoires"), ("gagne", "victoires"), ("bilan", "victoires"), ("encaiss", "encaisses"),
           ("match", "matchs")]
# last names that are also common words / team names: never used as player aliases
ALIAS_STOPLIST = {"france", "paris", "lens", "nice", "monde", "coupe", "euro", "match", "but", "buts", "reims",
                  "brest", "lyon", "nantes", "metz", "lorient", "angers", "toulouse", "monaco", "rennes", "lille",
                  "troyes", "bordeaux", "auxerre", "clermont", "strasbourg", "montpellier", "ajaccio", "final"}

_DATE_LONG = r"(?<![0-9a-z])(1er|[0-9]{1,2}) (" + "|".join(MONTHS) + r") ([0-9]{4})(?![0-9a-z])"
_DATE_NUM = r"(?<![0-9])([0-9]{1,2})/([0-9]{1,2})/([0-9]{2,4})(?![0-9])"
_DATE_ISO = r"(?<![0-9])([0-9]{4})-([0-9]{2})-([0-9]{2})(?![0-9])"
_SEASON = r"(?<![0-9])(?:20)?([0-9]{2}) ?[/-] ?(?:20)?([0-9]{2})(?![0-9/])"
_YEAR = r"(?<![0-9])(19[0-9]{2}|20[0-9]{2})(?![0-9])"


def fold(text: str) -> str:
    """Lowercase and strip accents (same as grounded_rag.text.fold)."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def _fold_with_map(text: str) -> tuple[str, list[int]]:
    """Folded text + for each folded character, the index of the original character it comes from."""
    out, idx = [], []
    for i, ch in enumerate(text):
        f = fold(ch).replace("’", "'")
        out.append(f)
        idx += [i] * len(f)
    return "".join(out), idx


def date_fr(iso: str) -> str:
    y, m, d = (int(p) for p in iso.split("-"))
    return f"{'1er' if d == 1 else d} {MONTHS_FR[m - 1]} {y}"


@dataclass
class Rule:
    pattern: str  # folded literal
    kind: str  # player | team | comp | stage | syn | oos
    value: str


@dataclass
class Analysis:
    question: str
    canonical: str
    competitions: list[str] = field(default_factory=list)
    teams: list[str] = field(default_factory=list)
    players: list[str] = field(default_factory=list)
    date: str | None = None
    stage: str | None = None
    doc_type: str | None = None
    out_of_scope: str | None = None
    focus_team: str | None = None  # "Qui a marqué POUR le Canada contre la Croatie ?" -> Canada
    ranking: str | None = None  # "buteurs": answered from the "Meilleurs buteurs" list of the corpus
    comparison: dict | None = None  # {"kind": "player"|"team", "entities": [...], "metric": str}

    def filters(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k not in ("question", "canonical", "comparison") and v}


class Lexicon:
    """Alias rules built from data/entities.json (written by the corpus builder)."""

    def __init__(self, entities: dict):
        rules: list[Rule] = []
        seen: set[tuple[str, str]] = set()

        def add(pattern: str, kind: str, value: str) -> None:
            p = fold(pattern).replace("’", "'").strip()
            if len(p) >= 2 and (p, kind) not in seen:
                seen.add((p, kind))
                rules.append(Rule(p, kind, value))

        for player, aliases in entities["players"].items():
            add(player, "player", player)
            for a in aliases:
                if fold(a) not in ALIAS_STOPLIST:
                    add(a, "player", player)
        for team, aliases in entities["teams"].items():
            add(team, "team", team)
            for a in aliases:
                add(a, "team", team)
        for comp, aliases in entities["competitions"].items():
            add(comp, "comp", comp)
            for a in aliases:
                add(a, "comp", COMP_GENERIC.get(fold(a), comp))
        for pattern, comp in COMP_GENERIC.items():
            add(pattern, "comp", comp)
        add("ligue 1", "comp", "Ligue 1")
        add("l1", "comp", "Ligue 1")
        for pattern, label in STAGES:
            add(pattern, "stage", label)
        for pattern, repl in SYNONYMS:
            add(pattern, "syn", repl)
        for pattern in OUT_OF_SCOPE + OUT_OF_SCOPE_TOPICS:
            add(pattern, "oos", pattern)
        self.rules = rules

    @classmethod
    def load(cls, path: str | Path = ENTITIES_PATH) -> Lexicon:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def export(self) -> list[list[str]]:
        """Compact rules for the JavaScript port: [pattern, kind, value]."""
        return [[r.pattern, r.kind, r.value] for r in self.rules]


def _find(pattern: str, text: str) -> list[tuple[int, int]]:
    """Occurrences of a folded literal, on word boundaries (letters/digits never glued to the match)."""
    out, start = [], 0
    while True:
        i = text.find(pattern, start)
        if i < 0:
            return out
        j = i + len(pattern)
        before = text[i - 1] if i > 0 else " "
        after = text[j] if j < len(text) else " "
        if not (before.isalnum() or after.isalnum()):
            out.append((i, j))
        start = i + 1


def _regex_spans(folded: str) -> list[tuple[int, int, str, str]]:
    """Dates, seasons and years: (start, end, kind, value)."""
    spans: list[tuple[int, int, str, str]] = []
    for m in re.finditer(_DATE_LONG, folded):
        d = 1 if m.group(1) == "1er" else int(m.group(1))
        spans.append((m.start(), m.end(), "date", f"{m.group(3)}-{MONTHS.index(m.group(2)) + 1:02d}-{d:02d}"))
    for m in re.finditer(_DATE_NUM, folded):
        y = m.group(3) if len(m.group(3)) == 4 else "20" + m.group(3)
        spans.append((m.start(), m.end(), "date", f"{y}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"))
    for m in re.finditer(_DATE_ISO, folded):
        spans.append((m.start(), m.end(), "date", m.group(0)))
    for m in re.finditer(_SEASON, folded):
        a, b = int(m.group(1)), int(m.group(2))
        if b == a + 1:
            spans.append((m.start(), m.end(), "season", f"20{a:02d}/20{b:02d}"))
    for m in re.finditer(_YEAR, folded):
        spans.append((m.start(), m.end(), "year", m.group(1)))
    return spans


def analyze(question: str, lexicon: Lexicon) -> Analysis:
    folded, idx = _fold_with_map(question)
    cands: list[tuple[int, int, int, str, str]] = []  # (start, end, order, kind, value)
    for order, r in enumerate(lexicon.rules):
        for i, j in _find(r.pattern, folded):
            cands.append((i, j, order, r.kind, r.value))
    for i, j, kind, value in _regex_spans(folded):
        cands.append((i, j, -1, kind, value))
    # longest match first, then leftmost, then rule order; matches never overlap
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[0], c[2]))
    taken: list[tuple[int, int, str, str]] = []
    for i, j, _, kind, value in cands:
        if all(j <= a or i >= b for a, b, *_ in taken):
            taken.append((i, j, kind, value))
    taken.sort()

    a = Analysis(question=question, canonical=question)
    has_l1 = any(k == "comp" and v == "Ligue 1" for *_, k, v in taken)
    years = [v for *_, k, v in taken if k == "year"]
    replacements: list[tuple[int, int, str]] = []
    for i, j, kind, value in taken:
        repl = None
        if kind == "player":
            a.players.append(value) if value not in a.players else None
            repl = value
        elif kind == "team":
            a.teams.append(value) if value not in a.teams else None
            repl = value
        elif kind == "comp":
            if value == "Ligue 1":
                seasons = [v for *_, k, v in taken if k == "season"]
                if not seasons:
                    for c in ("Ligue 1 2021/2022", "Ligue 1 2022/2023"):
                        a.competitions.append(c) if c not in a.competitions else None
                repl = "Ligue 1"
            else:
                # a generic name followed by another year ("Mondial 2018") is out of scope
                nxt = [y for (yi, yj, k, y) in taken if k == "year" and yi >= j and yi - j <= 1]
                if nxt and nxt[0] not in value:
                    a.out_of_scope = f"{value.rsplit(' ', 1)[0]} {nxt[0]}"
                a.competitions.append(value) if value not in a.competitions else None
                repl = value
        elif kind == "season":
            comp = SEASONS.get(value)
            if comp is None:
                a.out_of_scope = f"saison {value}"
            else:
                a.competitions.append(comp) if comp not in a.competitions else None
                repl = value if has_l1 else f"Ligue 1 {value}"
        elif kind == "date":
            a.date = value
            try:
                repl = date_fr(value)
            except (ValueError, IndexError):
                repl = None
        elif kind == "stage":
            a.stage = value
            repl = value
        elif kind == "syn":
            repl = value
        elif kind == "oos":
            a.out_of_scope = value
        if repl is not None:
            replacements.append((idx[i], idx[j - 1] + 1, repl))
    # a year outside the covered editions ("en 2018", "Euro 2020") is out of scope
    covered = {"2021", "2022", "2023", "2024"}
    if any(y not in covered for y in years):
        a.out_of_scope = a.out_of_scope or f"année {next(y for y in years if y not in covered)}"
    if a.date and a.date[:4] not in covered:
        a.out_of_scope = a.out_of_scope or f"date {a.date}"

    out, last = [], 0
    for s, e, r in replacements:
        out.append(question[last:s])
        out.append(r)
        last = e
    out.append(question[last:])
    a.canonical = re.sub(r"\s+", " ", "".join(out)).strip()

    # scorer question naming two teams: the team after "pour" / "but de" is the one asked about
    if len(a.teams) >= 2 and any(c in folded for c in SCORER_CUES):
        for i, _, kind, value in taken:
            if kind == "team" and folded[:i].endswith(FOCUS_BEFORE):
                a.focus_team = value
                break

    # comparison between entities of the same kind (decomposed into one sub-question per entity)
    cue = any(_find(c, folded) for c in COMPARISON_CUES)
    match_q = bool(a.date or a.stage) or any(_find(c, folded) for c in MATCH_CUES)
    metric = next((m for p, m in METRICS if p in folded), "buts")
    if cue and len(a.players) >= 2:
        a.comparison = {"kind": "player", "entities": list(a.players), "metric": metric}
    elif cue and len(a.teams) >= 2 and not match_q and a.competitions:
        a.comparison = {"kind": "team", "entities": list(a.teams), "metric": metric}

    # rankings: only the goal scorers of one competition (or of one team in it) are listed in the corpus
    canon = fold(a.canonical).replace("’", "'")

    def said(cues: list[str]) -> bool:
        return any(_find(c, folded) or _find(c, canon) for c in cues)

    if not a.comparison and len(a.players) < 2 and len(a.teams) < 2 and not a.out_of_scope:
        if _find("match le plus prolifique", canon):
            pass  # stated in the corpus for each competition
        elif said(SCORER_RANKING_CUES):
            if a.date or a.stage or said(SCORER_RANKING_LIMITS):
                a.out_of_scope = "ce classement n'est pas dans le corpus"
            elif len(a.competitions) != 1:
                a.out_of_scope = "précisez une compétition et une saison pour un classement des buteurs"
            elif a.competitions[0].startswith("Ligue 1") and a.teams != ["Paris Saint-Germain"]:
                a.out_of_scope = "classement des buteurs de Ligue 1, seuls les matchs du PSG sont couverts"
            else:
                a.ranking = "buteurs"
        elif said(OTHER_RANKING_CUES):
            a.out_of_scope = "ce classement n'est pas dans le corpus"

    # "Contre qui la France a perdu en demi-finale ?": the answer is the result of that match
    if len(a.teams) == 1 and a.stage and a.stage != "Phase de groupes" and not a.players and not a.out_of_scope \
            and said(OPPONENT_CUES):
        comp = f" en {a.competitions[0]}" if len(a.competitions) == 1 else ""
        a.canonical = f"Score final {a.teams[0]}{comp} {a.stage}"

    # document type the question is most likely about
    if a.date or a.stage or (len(a.teams) >= 2 and not a.comparison):
        a.doc_type = "match"
    elif a.ranking:
        a.doc_type = "team" if a.teams else "competition"
    elif a.players and not a.comparison and not match_q:
        a.doc_type = "player"
    elif len(a.teams) == 1 and not a.players and not match_q:
        a.doc_type = "team"
    return a


_LEXICON: Lexicon | None = None


def default_lexicon() -> Lexicon:
    global _LEXICON
    if _LEXICON is None:
        _LEXICON = Lexicon.load()
    return _LEXICON


def extract_filters(question: str, lexicon: Lexicon | None = None) -> dict:
    """Metadata filters for a question: competitions, teams, players, date, stage, doc_type, out_of_scope."""
    return analyze(question, lexicon or default_lexicon()).filters()


def expand_query(question: str, lexicon: Lexicon | None = None) -> list[str]:
    """Query variants for retrieval: the rewrite in corpus vocabulary first, then the original question."""
    a = analyze(question, lexicon or default_lexicon())
    return list(dict.fromkeys([a.canonical, question]))
