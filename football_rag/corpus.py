"""Generate the Markdown corpus from StatsBomb Open Data (raw JSON).

Every sentence of every document is computed from the data: nothing is written by hand or by an LLM.
One fact per line, with the teams / competition repeated in the headings, so that a lexical retriever and an
extractive answerer can find and quote each fact on its own.

Data: StatsBomb Open Data (https://github.com/statsbomb/open-data), used under its licence, which requires
crediting StatsBomb as the data source.
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

STATSBOMB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITIONS: list[tuple[int, int, str]] = [
    (7, 108, "Ligue 1 2021/2022"),  # open data: PSG matches only
    (7, 235, "Ligue 1 2022/2023"),  # idem
    (43, 106, "Coupe du monde 2022"),
    (55, 282, "Euro 2024"),
]
ATTRIBUTION = "Source des données : StatsBomb Open Data (https://github.com/statsbomb/open-data)."

TEAM_FR = {
    "Albania": "Albanie", "Argentina": "Argentine", "Australia": "Australie", "Austria": "Autriche",
    "Belgium": "Belgique", "Brazil": "Brésil", "Cameroon": "Cameroun", "Canada": "Canada",
    "Costa Rica": "Costa Rica", "Croatia": "Croatie", "Czech Republic": "République tchèque",
    "Denmark": "Danemark", "Ecuador": "Équateur", "England": "Angleterre", "France": "France",
    "Georgia": "Géorgie", "Germany": "Allemagne", "Ghana": "Ghana", "Hungary": "Hongrie", "Iran": "Iran",
    "Italy": "Italie", "Japan": "Japon", "Mexico": "Mexique", "Morocco": "Maroc", "Netherlands": "Pays-Bas",
    "Poland": "Pologne", "Portugal": "Portugal", "Qatar": "Qatar", "Romania": "Roumanie",
    "Saudi Arabia": "Arabie saoudite", "Scotland": "Écosse", "Senegal": "Sénégal", "Serbia": "Serbie",
    "Slovakia": "Slovaquie", "Slovenia": "Slovénie", "South Korea": "Corée du Sud", "Spain": "Espagne",
    "Switzerland": "Suisse", "Tunisia": "Tunisie", "Turkey": "Turquie", "Ukraine": "Ukraine",
    "United States": "États-Unis", "Uruguay": "Uruguay", "Wales": "Pays de Galles",
    "OGC Nice": "Nice", "Olympique de Marseille": "Marseille",
}
# French article of each team name as used in the corpus ("la France", "l'Espagne", "les Pays-Bas", "Lens").
_FEM = {"Albanie", "Argentine", "Australie", "Autriche", "Belgique", "Croatie", "République tchèque", "France",
        "Géorgie", "Hongrie", "Pologne", "Roumanie", "Serbie", "Slovaquie", "Slovénie", "Suisse", "Tunisie",
        "Turquie", "Corée du Sud"}
_MASC = {"Brésil", "Cameroun", "Canada", "Costa Rica", "Danemark", "Ghana", "Japon", "Mexique", "Maroc", "Portugal",
         "Qatar", "Sénégal", "Pays de Galles", "Paris Saint-Germain", "Stade de Reims", "Stade Brestois"}
_PLUR = {"Pays-Bas", "États-Unis"}
_ELIDED = {"Allemagne", "Angleterre", "Arabie saoudite", "Écosse", "Espagne", "Italie", "Ukraine", "Équateur", "Iran",
           "Uruguay", "AC Ajaccio", "AS Monaco"}

# Other names people use for a team (query side: alias -> canonical corpus name). Stored in front matter too.
TEAM_ALIASES = {
    "Paris Saint-Germain": ["PSG", "Paris SG", "Paris", "le PSG", "les Parisiens"],
    "Marseille": ["OM", "Olympique de Marseille", "l'OM", "les Marseillais"],
    "Lyon": ["OL", "Olympique lyonnais", "les Lyonnais"],
    "Nice": ["OGC Nice", "les Niçois"], "Lille": ["LOSC", "les Lillois"], "Lens": ["RC Lens", "les Sang et Or"],
    "AS Monaco": ["Monaco", "ASM"], "Rennes": ["Stade rennais"], "Stade de Reims": ["Reims"],
    "Stade Brestois": ["Brest"], "Saint-Étienne": ["ASSE", "les Verts"], "AC Ajaccio": ["Ajaccio"],
    "Clermont Foot": ["Clermont"], "Montpellier": ["MHSC"], "Nantes": ["FC Nantes"], "Toulouse": ["TFC"],
    "Bordeaux": ["Girondins"], "Strasbourg": ["RC Strasbourg", "RCSA"], "Troyes": ["ESTAC"], "Lorient": ["FCL"],
    "France": ["les Bleus", "équipe de France", "Bleus"], "Argentine": ["Albiceleste", "Argentina"],
    "Espagne": ["Spain", "la Roja", "Roja"], "Allemagne": ["Germany", "Mannschaft", "la Mannschaft"],
    "Angleterre": ["England", "Three Lions"], "Pays-Bas": ["Hollande", "Netherlands", "Oranje"],
    "Brésil": ["Brazil", "Seleção", "Selecao"], "Maroc": ["Morocco", "Lions de l'Atlas"],
    "Italie": ["Italy", "Squadra Azzurra", "Azzurri"], "Belgique": ["Belgium", "Diables rouges"],
    "Portugal": ["Seleção das Quinas"], "Croatie": ["Croatia", "Vatreni"], "États-Unis": ["USA", "United States"],
    "Corée du Sud": ["South Korea", "Corée"], "Suisse": ["Switzerland", "la Nati"],
}
COMP_SEASON = {"Ligue 1 2021/2022": ("Ligue 1", "2021/2022"), "Ligue 1 2022/2023": ("Ligue 1", "2022/2023"),
               "Coupe du monde 2022": ("Coupe du monde", "2022"), "Euro 2024": ("Euro", "2024")}
COMP_ALIASES = {
    "Coupe du monde 2022": ["Mondial", "Mondial 2022", "Coupe du monde", "World Cup", "CDM", "Qatar 2022"],
    "Euro 2024": ["Euro", "Championnat d'Europe", "Championnat d'Europe 2024", "Euro en Allemagne"],
    "Ligue 1 2021/2022": ["Ligue 1 21/22", "L1 2021-2022", "saison 2021-2022", "2021/22"],
    "Ligue 1 2022/2023": ["Ligue 1 22/23", "L1 2022-2023", "saison 2022-2023", "2022/23"],
}


def art(team: str) -> str:
    """Team name with its article: 'la France', "l'Espagne", 'les Pays-Bas', 'le Maroc', 'Lens'."""
    if team in _ELIDED or ((team in _FEM or team in _MASC) and team[0] in "AEIOUÉ"):
        return f"l'{team}"
    if team in _FEM:
        return f"la {team}"
    if team in _MASC:
        return f"le {team}"
    if team in _PLUR:
        return f"les {team}"
    if team in _ELIDED:
        return f"l'{team}"
    return team


def de(team: str) -> str:
    """'de la France', "de l'Espagne", 'des Pays-Bas', 'du Maroc', 'de Lens'."""
    a = art(team)
    if a.startswith("le "):
        return "du " + a[3:]
    if a.startswith("les "):
        return "des " + a[4:]
    return f"d'{team}" if a == team and team[0] in "AEIOUÉ" else "de " + a


def front_matter(meta: dict) -> str:
    """YAML front matter (between --- lines) so an engine can filter on metadata. Read by football_rag.meta."""
    return "---\n" + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=10_000) + "---\n"


STAGE_FR = {
    "Group Stage": "Phase de groupes", "Round of 16": "Huitièmes de finale", "Quarter-finals": "Quarts de finale",
    "Semi-finals": "Demi-finales", "3rd Place Final": "Match pour la troisième place", "Final": "Finale",
    "Regular Season": "Championnat",
}
STAGE_ORDER = ["Group Stage", "Round of 16", "Quarter-finals", "Semi-finals", "3rd Place Final", "Final"]
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
          "novembre", "décembre"]
ON_TARGET = {"Goal", "Saved", "Saved to Post", "Saved To Post"}
CARD_FR = {"Yellow Card": "carton jaune", "Second Yellow": "second carton jaune", "Red Card": "carton rouge"}


def team_fr(name: str) -> str:
    return TEAM_FR.get(name, name)


def plural(n: int, word: str, plural_form: str | None = None) -> str:
    """'1 victoire', '0 victoire', '3 victoires' (French: plural from 2)."""
    return f"{n} {word if n < 2 else (plural_form or word + 's')}"


def the(comp: str) -> str:
    """French article: 'la Coupe du monde 2022', "l'Euro 2024", 'la Ligue 1 2021/2022'."""
    return f"l'{comp}" if comp[0] in "AEIOUÉ" else f"la {comp}"


def xg_fr(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def date_fr(iso: str) -> str:
    y, m, d = (int(p) for p in iso.split("-"))
    return f"{'1er' if d == 1 else d} {MONTHS[m - 1]} {y}"


def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


# ------------------------------------------------------------------------------------------------ download


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for _ in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=90).read()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception as exc:  # network hiccup: retry
            last = exc
    raise RuntimeError(f"cannot download {url}: {last}")


def download(raw: Path, workers: int = 8) -> None:
    """Download matches, lineups and events for the 4 competitions (~540 MB, cached)."""
    ids: list[int] = []
    for comp, season, _ in COMPETITIONS:
        dest = raw / "matches" / f"{comp}_{season}.json"
        _fetch(f"{STATSBOMB_BASE}/matches/{comp}/{season}.json", dest)
        ids += [m["match_id"] for m in json.loads(dest.read_text(encoding="utf-8"))]
    jobs = [(f"{STATSBOMB_BASE}/{k}/{m}.json", raw / k / f"{m}.json") for m in ids for k in ("lineups", "events")]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _fetch(*j), jobs))
    log.info("%d matches downloaded to %s", len(ids), raw)


# ------------------------------------------------------------------------------------------------ parsing


@dataclass
class Goal:
    minute: int
    period: int
    scorer: str
    team: str
    kind: str = ""  # "penalty" | "contre son camp" | ""
    assist: str | None = None


@dataclass
class Match:
    id: int
    comp: str
    date: str
    stage: str
    week: int | None
    group: str | None
    stadium: str | None
    stadium_country: str | None
    referee: str | None
    home: str
    away: str
    home_score: int
    away_score: int
    goals: list[Goal] = field(default_factory=list)
    xg: dict = field(default_factory=dict)
    shots: dict = field(default_factory=dict)
    on_target: dict = field(default_factory=dict)
    starters: dict = field(default_factory=dict)
    cards: list[tuple] = field(default_factory=list)  # (time, player, team, card, period)
    shootout: dict | None = None
    players: dict = field(default_factory=dict)  # player -> per-match stats
    subs: list[tuple[int, int, str, str, str]] = field(default_factory=list)  # (minute, period, off, on, team)
    xg_period: dict = field(default_factory=dict)  # team -> {period: xG}
    full_names: dict = field(default_factory=dict)  # display name -> full StatsBomb name

    @property
    def doc(self) -> str:
        return f"match-{self.date}-{slug(self.home)}-{slug(self.away)}.md"

    @property
    def title(self) -> str:
        return f"{team_fr(self.home)} - {team_fr(self.away)}"

    @property
    def stage_fr(self) -> str:
        if self.stage == "Regular Season":
            return f"Championnat, journée {self.week}" if self.week else "Championnat"
        return STAGE_FR.get(self.stage, self.stage)

    def winner(self) -> str | None:
        if self.home_score != self.away_score:
            return self.home if self.home_score > self.away_score else self.away
        if self.shootout:
            h, a = self.shootout[self.home], self.shootout[self.away]
            return self.home if h > a else self.away
        return None


def _display_names(lineups: list[dict]) -> dict[int, str]:
    return {p["player_id"]: p.get("player_nickname") or p["player_name"] for t in lineups for p in t["lineup"]}


def _full_names(lineups: list[dict]) -> dict[str, str]:
    return {(p.get("player_nickname") or p["player_name"]): p["player_name"] for t in lineups for p in t["lineup"]}


def parse_match(meta: dict, comp_label: str, events: list[dict], lineups: list[dict]) -> Match:
    names = _display_names(lineups)
    home, away = meta["home_team"]["home_team_name"], meta["away_team"]["away_team_name"]
    m = Match(
        id=meta["match_id"], comp=comp_label, date=meta["match_date"], stage=meta["competition_stage"]["name"],
        week=meta.get("match_week"), group=meta["home_team"].get("home_team_group"),
        stadium=(meta.get("stadium") or {}).get("name"),
        stadium_country=((meta.get("stadium") or {}).get("country") or {}).get("name"),
        referee=(meta.get("referee") or {}).get("name"),
        home=home, away=away, home_score=meta["home_score"], away_score=meta["away_score"],
    )
    m.full_names = _full_names(lineups)
    for t in (home, away):
        m.xg[t], m.shots[t], m.on_target[t] = 0.0, 0, 0
        m.xg_period[t] = defaultdict(float)
    # events / lineups sometimes use a shorter team name than the match metadata: map by id
    team_by_id = {meta["home_team"]["home_team_id"]: home, meta["away_team"]["away_team_id"]: away}
    by_id = {e["id"]: e for e in events}
    shootout: dict[str, int] = defaultdict(int)
    has_shootout = False

    def pname(e: dict) -> str:
        p = e.get("player") or {}
        return names.get(p.get("id"), p.get("name", "?"))

    def pstat(player: str, team: str) -> dict:
        return m.players.setdefault(player, {"team": team, "goals": 0, "pens": 0, "xg": 0.0, "shots": 0,
                                             "assists": 0})

    for e in events:
        typ = e["type"]["name"]
        team = team_by_id.get(e["team"]["id"], e["team"]["name"])
        if typ == "Shot":
            s = e["shot"]
            outcome = s["outcome"]["name"]
            if e["period"] == 5:
                has_shootout = True
                shootout[team] += outcome == "Goal"
                continue
            xg = float(s.get("statsbomb_xg") or 0.0)
            m.xg[team] += xg
            m.xg_period[team][e["period"]] += xg
            m.shots[team] += 1
            m.on_target[team] += outcome in ON_TARGET
            st = pstat(pname(e), team)
            st["shots"] += 1
            st["xg"] += xg
            if outcome == "Goal":
                pen = s.get("type", {}).get("name") == "Penalty"
                assist = None
                kp = by_id.get(s.get("key_pass_id") or "")
                if kp and (kp.get("pass") or {}).get("goal_assist"):
                    assist = pname(kp)
                    pstat(assist, team)["assists"] += 1
                st["goals"] += 1
                st["pens"] += pen
                m.goals.append(Goal(e["minute"], e["period"], pname(e), team, "penalty" if pen else "", assist))
        elif typ == "Substitution":
            on = (e.get("substitution") or {}).get("replacement") or {}
            m.subs.append((e["minute"], e["period"], pname(e), names.get(on.get("id"), on.get("name", "?")), team))
        elif typ == "Own Goal Against":
            beneficiary = away if team == home else home
            m.goals.append(Goal(e["minute"], e["period"], pname(e), beneficiary, "contre son camp"))
    if has_shootout:
        m.shootout = {home: shootout[home], away: shootout[away]}
    for t in lineups:
        team = team_by_id.get(t["team_id"], t["team_name"])
        m.starters[team] = [names[p["player_id"]] for p in t["lineup"]
                            if any(pos.get("start_reason") == "Starting XI" for pos in p["positions"])]
        for p in t["lineup"]:
            if p["positions"]:
                pstat(names[p["player_id"]], team)
            for c in p.get("cards", []):
                m.cards.append((c.get("time", ""), names[p["player_id"]], team, c["card_type"], c.get("period", 0)))
    m.goals.sort(key=lambda g: (g.period, g.minute))
    m.subs.sort(key=lambda x: (x[1], x[0]))
    m.xg_period = {t: dict(v) for t, v in m.xg_period.items()}
    m.cards.sort(key=lambda c: (int(c[0].split(":")[0]) if c[0] else 0))
    return m


def load_matches(raw: Path) -> list[Match]:
    out: list[Match] = []
    for comp, season, label in COMPETITIONS:
        metas = json.loads((raw / "matches" / f"{comp}_{season}.json").read_text(encoding="utf-8"))
        for meta in metas:
            mid = meta["match_id"]
            events = json.loads((raw / "events" / f"{mid}.json").read_text(encoding="utf-8"))
            lineups = json.loads((raw / "lineups" / f"{mid}.json").read_text(encoding="utf-8"))
            out.append(parse_match(meta, label, events, lineups))
    out.sort(key=lambda m: (m.date, m.id))
    return out


# ------------------------------------------------------------------------------------------------ writing


def score_line(m: Match) -> str:
    s = f"{team_fr(m.home)} {m.home_score} - {m.away_score} {team_fr(m.away)}"
    if m.shootout:
        s += (f", {team_fr(m.winner())} vainqueur aux tirs au but "
              f"({m.shootout[m.home]} - {m.shootout[m.away]})")
    return s


def _minute_of_card(time: str) -> int | None:
    return int(time.split(":")[0]) + 1 if time else None


def halftime(m: Match) -> tuple[int, int]:
    """Score at half-time, from the goals of the first period (own goals count for the team credited)."""
    first = [g for g in m.goals if g.period == 1]
    return sum(g.team == m.home for g in first), sum(g.team == m.away for g in first)


def team_aliases(team: str) -> list[str]:
    fr = team_fr(team)
    out = list(TEAM_ALIASES.get(fr, []))
    if team != fr:
        out.append(team)  # English StatsBomb name
    return out


def match_meta(m: Match) -> dict:
    base, season = COMP_SEASON[m.comp]
    players = sorted({p for p in m.players} | {x[3] for x in m.subs})
    return {
        "type": "match", "competition": m.comp, "competition_base": base, "season": season, "date": m.date,
        "stage": STAGE_FR.get(m.stage, m.stage), "teams": [team_fr(m.home), team_fr(m.away)],
        "home": team_fr(m.home), "away": team_fr(m.away), "score": f"{m.home_score} - {m.away_score}",
        "winner": team_fr(m.winner()) if m.winner() else None,
        "scorers": sorted({g.scorer for g in m.goals}), "players": players,
        "aliases": sorted({a for t in (m.home, m.away) for a in team_aliases(t)} | set(COMP_ALIASES[m.comp])),
    }


def match_doc(m: Match) -> str:
    h, a = team_fr(m.home), team_fr(m.away)
    head = f"Match {m.title} · {m.comp} · {m.stage_fr} · {date_fr(m.date)}"
    lines = [front_matter(match_meta(m)) + f"# {head}", "", "## Résumé du match"]
    place = f" au stade {m.stadium}" + (f" ({m.stadium_country})" if m.stadium_country else "") if m.stadium else ""
    group = f", groupe {m.group}" if m.group else ""
    lines.append(f"Le match {h} - {a} s'est joué le {date_fr(m.date)} ({m.date}){place}, en {m.comp}, "
                 f"{m.stage_fr}{group}.")
    lines.append(f"Score final du match {h} - {a} : {score_line(m)}.")
    w = m.winner()
    lines.append(f"Vainqueur du match {h} - {a} : {team_fr(w)}." if w else f"Le match {h} - {a} s'est terminé "
                 f"sur un match nul.")
    if m.referee:
        lines.append(f"Arbitre du match {h} - {a} : {m.referee}.")

    # ---- natural narrative (every number computed from the events)
    lines += ["", "## Récit du match"]
    hs, as_ = m.home_score, m.away_score
    if hs != as_:
        wt, lt = (h, a) if hs > as_ else (a, h)
        ws, ls = max(hs, as_), min(hs, as_)
        lines.append(f"{art(wt)[0].upper() + art(wt)[1:]} a battu {art(lt)} {ws} à {ls} en {m.comp} "
                     f"({m.stage_fr}, {date_fr(m.date)}).")
    elif m.shootout:
        wt = team_fr(w)
        lt = a if wt == h else h
        draw = "un match nul et vierge" if hs == 0 else f"un match nul {hs} partout"
        lines.append(f"Après {draw}, {art(wt)} l'a emporté aux tirs au but face à {art(lt)} "
                     f"({m.shootout[m.winner()]} - {m.shootout[m.away if m.winner() == m.home else m.home]}).")
    else:
        draw = "sans but (0 - 0)" if hs == 0 else f"sur un nul {hs} partout"
        lines.append(f"{art(h)[0].upper() + art(h)[1:]} et {art(a)} se sont quittés {draw} en {m.comp} "
                     f"({m.stage_fr}, {date_fr(m.date)}).")
    hh, ha = halftime(m)
    lines.append(f"À la mi-temps du match {h} - {a}, le score était de {hh} - {ha}.")
    scored = [g for g in m.goals]
    if scored:
        g = scored[0]
        who = f"{g.scorer} contre son camp" if g.kind == "contre son camp" else g.scorer
        lines.append(f"Le premier but du match {h} - {a} a été marqué par {who} ({team_fr(g.team)}) "
                     f"à la {g.minute + 1}e minute.")
    xh, xa = m.xg[m.home], m.xg[m.away]
    if abs(xh - xa) >= 0.005:
        top, low = ((h, xh), (a, xa)) if xh > xa else ((a, xa), (h, xh))
        lines.append(f"Aux xG (buts attendus), {art(top[0])} ({xg_fr(top[1])}) a dominé {art(low[0])} "
                     f"({xg_fr(low[1])}) dans le match {h} - {a}.")

    lines += ["", "## Buts et buteurs"]
    if not m.goals:
        lines.append(f"Aucun but n'a été marqué pendant le match {h} - {a}.")
    for g in m.goals:
        assist = f", passe décisive de {g.assist}" if g.assist else ""
        if g.kind == "contre son camp":
            lines.append(f"{g.scorer} a marqué contre son camp à la {g.minute + 1}e minute, but accordé à "
                         f"{team_fr(g.team)}.")
        else:
            pen = ", sur penalty" if g.kind == "penalty" else ""
            lines.append(f"{g.scorer} a marqué pour {team_fr(g.team)} à la {g.minute + 1}e minute{pen}{assist}.")
    lines += ["", "## xG et tirs"]
    for t in (m.home, m.away):
        lines.append(f"{team_fr(t)} : {xg_fr(m.xg[t])} xG, {plural(m.shots[t], 'tir')} dont "
                         f"{plural(m.on_target[t], 'cadré')}.")
    lines += ["", "## xG par mi-temps"]
    for t in (m.home, m.away):
        per = m.xg_period.get(t, {})
        extra = per.get(3, 0.0) + per.get(4, 0.0)
        ext = f" et {xg_fr(extra)} xG en prolongation" if (3 in per or 4 in per) else ""
        lines.append(f"{team_fr(t)} : {xg_fr(per.get(1, 0.0))} xG en première période, "
                     f"{xg_fr(per.get(2, 0.0))} xG en seconde période{ext}.")
    # ---- minute-by-minute timeline (goals, cards, substitutions)
    events: list[tuple[int, int, str]] = []
    for g in m.goals:
        if g.kind == "contre son camp":
            txt = f"but contre son camp de {g.scorer}, accordé à {team_fr(g.team)}"
        else:
            txt = f"but de {g.scorer} pour {team_fr(g.team)}" + (" sur penalty" if g.kind == "penalty" else "")
        events.append((g.period, g.minute + 1, txt))
    for time, player, team, card, period in m.cards:
        minute = _minute_of_card(time)
        if minute:
            events.append((period or (1 if minute <= 45 else 2), minute,
                           f"{CARD_FR.get(card, card)} pour {player} ({team_fr(team)})"))
    for minute, period, off, on, team in m.subs:
        events.append((period, minute + 1, f"{on} remplace {off} ({team_fr(team)})"))
    if events:
        lines += ["", "## Déroulé du match minute par minute"]
        for _, minute, txt in sorted(events, key=lambda e: (e[0], e[1])):
            lines.append(f"{minute}e : {txt}.")

    lines += ["", "## Titulaires"]
    for t in (m.home, m.away):
        lines.append(f"Titulaires côté {team_fr(t)} (match {h} - {a}) : {', '.join(m.starters.get(t, []))}.")
    lines += ["", "## Source des données", ATTRIBUTION, ""]
    return "\n".join(lines)


def _team_record(team: str, ms: list[Match]) -> dict:
    r = {"j": 0, "v": 0, "n": 0, "d": 0, "bp": 0, "bc": 0, "xg": 0.0, "xga": 0.0}
    for m in ms:
        home = m.home == team
        gf, ga = (m.home_score, m.away_score) if home else (m.away_score, m.home_score)
        opp = m.away if home else m.home
        r["j"] += 1
        r["bp"] += gf
        r["bc"] += ga
        r["xg"] += m.xg[team]
        r["xga"] += m.xg[opp]
        if gf > ga:
            r["v"] += 1
        elif gf < ga:
            r["d"] += 1
        else:
            r["n"] += 1
    return r


def team_doc(team: str, comp: str, ms: list[Match], scorers: list[tuple[str, int]]) -> str:
    t = team_fr(team)
    r = _team_record(team, ms)
    base, season = COMP_SEASON[comp]
    meta = {"type": "team", "competition": comp, "competition_base": base, "season": season, "teams": [t],
            "players": [p for p, _ in scorers], "aliases": team_aliases(team) + COMP_ALIASES[comp]}
    lines = [front_matter(meta) + f"# {t} · {comp}", "", f"## Bilan de {t} en {comp}"]
    lines.append(f"{t} a joué {plural(r['j'], 'match', 'matchs')} en {comp} : {plural(r['v'], 'victoire')}, "
                 f"{plural(r['n'], 'nul')} et {plural(r['d'], 'défaite')} "
                 f"(après prolongations, hors tirs au but).")
    cap = art(t)[0].upper() + art(t)[1:]

    lines.append(f"En {comp}, {art(t)} a remporté {r['v']} de ses {plural(r['j'], 'match', 'matchs')}, "
                 f"avec une différence de buts de {r['bp'] - r['bc']:+d}.")
    wins = [m for m in ms if m.winner() == team and m.home_score != m.away_score]
    losses = [m for m in ms if m.winner() not in (team, None) and m.home_score != m.away_score]
    if wins or losses:
        # own section: these sentences name the opponents and must not compete with the opponents' "Bilan"
        lines += ["", f"## Résultats marquants {de(t)} en {comp}"]
    if wins:
        big = max(wins, key=lambda m: (abs(m.home_score - m.away_score), m.home_score + m.away_score, m.date))
        lines.append(f"Plus large victoire {de(t)} en {comp} : {score_line(big)} ({big.stage_fr}, "
                     f"{date_fr(big.date)}).")
    if losses:
        lines.append(f"{cap} a perdu {plural(len(losses), 'match', 'matchs')} en {comp} : "
                     + ", ".join(f"contre {art(team_fr(m.away if m.home == team else m.home))} ({score_line(m)})"
                                 for m in losses) + ".")
    # same counts with the plural nouns always written ("victoires : 0"), in a section of their own so that
    # "combien de victoires ?" finds them without competing with the "Bilan" sentences
    lines += ["", f"## Victoires, nuls et défaites {de(t)} en {comp}"]
    lines.append(f"Victoires : {r['v']}, nuls : {r['n']}, défaites : {r['d']} pour {art(t)} en {comp} "
                 f"({r['j']} matchs joués).")
    lines += ["", f"## Buts marqués et encaissés par {t} en {comp}"]
    lines.append(f"{t} a marqué {plural(r['bp'], 'but')} et en a encaissé {r['bc']} en {comp}.")
    lines += ["", f"## xG de {t} en {comp}"]
    lines.append(f"{t} a créé {xg_fr(r['xg'])} xG et en a concédé {xg_fr(r['xga'])} en {comp}.")
    lines += ["", f"## Parcours de {t} en {comp}"]
    if comp.startswith("Ligue 1"):
        lines.append(f"Les données ouvertes StatsBomb de {the(comp)} ne contiennent que les matchs du PSG.")
    else:
        last = max(ms, key=lambda m: (STAGE_ORDER.index(m.stage) if m.stage in STAGE_ORDER else 0, m.date))
        if last.stage == "Final":
            res = "a remporté" if last.winner() == team else "a perdu"
            lines.append(f"{t} {res} la finale de {the(comp)}.")
        else:
            lines.append(f"Dernier match de {t} en {comp} : {STAGE_FR[last.stage]}.")
    if scorers:
        top = ", ".join(f"{p} ({g} but{'s' if g > 1 else ''})" for p, g in scorers[:5])
        lines += ["", f"## Meilleurs buteurs de {t} en {comp}"]
        lines.append(f"Meilleurs buteurs de {t} en {comp} : {top}.")
    lines += ["", f"## Résultats de {t} en {comp}"]
    for m in ms:
        lines.append(f"{m.stage_fr} ({date_fr(m.date)}) : {score_line(m)}.")
    lines += ["", "## Source des données", ATTRIBUTION, ""]
    return "\n".join(lines)


def _signed(x: float) -> str:
    return ("+" if x >= 0 else "−") + xg_fr(abs(x))


def player_doc(player: str, comp: str, s: dict) -> str:
    t = team_fr(s["team"])
    base, season = COMP_SEASON[comp]
    aliases = sorted({a for a in (s.get("full_name"), player.split()[-1]) if a and a != player})
    meta = {"type": "player", "competition": comp, "competition_base": base, "season": season, "teams": [t],
            "players": [player], "aliases": aliases + COMP_ALIASES[comp]}
    lines = [front_matter(meta) + f"# {player} · {comp}", "", f"## Matchs joués par {player} en {comp}"]
    played = plural(s["matches"], "match", "matchs")
    lines.append(f"{player} ({t}) a joué {played} en {comp}, dont {s['starts']} comme titulaire.")
    pen = f", dont {s['pens']} sur penalty" if s["pens"] else ""
    lines += ["", f"## Buts marqués par {player} en {comp}"]
    lines.append(f"{player} a marqué {plural(s['goals'], 'but')} en {comp}{pen} (hors tirs au but).")
    if s["goals"] and s["matches"]:
        lines.append(f"Avec {t}, {player} a trouvé le chemin des filets {s['goals']} fois en "
                     f"{plural(s['matches'], 'match', 'matchs')} de {comp}, soit "
                     f"{xg_fr(s['goals'] / s['matches'])} but par match.")
    if s["shots"]:
        conv = round(100 * s["goals"] / s["shots"])
        lines.append(f"{player} a converti {s['goals']} de ses {plural(s['shots'], 'tir')} en {comp} "
                     f"({conv} % de réussite), pour un écart buts - xG de {_signed(s['goals'] - s['xg'])}.")
    lines += ["", f"## xG de {player} en {comp}"]
    lines.append(f"{player} totalise {xg_fr(s['xg'])} xG en {comp}, pour {plural(s['shots'], 'tir')}.")
    lines += ["", f"## Passes décisives de {player} en {comp}"]
    lines.append(f"{player} a délivré {plural(s['assists'], 'passe décisive', 'passes décisives')} en {comp}.")
    if s["goal_lines"]:
        # one sentence: the per-goal detail must not out-rank the season total for "combien de buts" questions
        lines += ["", f"## Liste des buts de {player} en {comp}"]
        lines.append(f"Détail des buts de {player} en {comp} : " + " ; ".join(s["goal_lines"]) + ".")
    lines += ["", "## Source des données", ATTRIBUTION, ""]
    return "\n".join(lines)


def competition_doc(comp: str, ms: list[Match], top: list[tuple[str, str, int, float]]) -> str:
    base, season = COMP_SEASON[comp]
    meta = {"type": "competition", "competition": comp, "competition_base": base, "season": season,
            "players": [p for p, *_ in top], "aliases": COMP_ALIASES[comp]}
    lines = [front_matter(meta) + f"# {comp} · vue d'ensemble", "", f"## Couverture des données {comp}"]
    if comp.startswith("Ligue 1"):
        lines.append(f"Les données ouvertes StatsBomb de {the(comp)} contiennent {len(ms)} matchs, "
                     f"uniquement ceux du PSG.")
    else:
        lines.append(f"Les données ouvertes StatsBomb de {the(comp)} contiennent les {len(ms)} matchs "
                     f"de la compétition.")
        final = [m for m in ms if m.stage == "Final"]
        if final:
            f = final[0]
            lines += ["", f"## Vainqueur de {the(comp)}"]
            lines.append(f"{team_fr(f.winner())} a remporté {the(comp)} en battant "
                         f"{team_fr(f.away if f.winner() == f.home else f.home)} en finale.")
            lines.append(f"Finale de {the(comp)} ({date_fr(f.date)}) : {score_line(f)}.")
    goals = sum(m.home_score + m.away_score for m in ms)
    lines += ["", f"## Nombre de buts en {comp}"]
    lines.append(f"Les {len(ms)} matchs de {the(comp)} présents dans les données comptent {goals} buts au total.")
    if ms:
        lines.append(f"Moyenne de buts par match en {comp} : {xg_fr(goals / len(ms))}.")
        big = max(ms, key=lambda m: (m.home_score + m.away_score, m.date))
        lines.append(f"Match le plus prolifique de {the(comp)} dans les données : {score_line(big)} "
                     f"({big.stage_fr}, {date_fr(big.date)}).")
    lines += ["", f"## Meilleurs buteurs {comp}"]
    for rank, (p, team, g, xg) in enumerate(top, start=1):
        lines.append(f"{rank}. {p} ({team_fr(team)}) : {plural(g, 'but')} pour {xg_fr(xg)} xG en {comp}.")
    lines += ["", "## Source des données", ATTRIBUTION, ""]
    return "\n".join(lines)


def build_corpus(raw: Path, out: Path, min_player_goals: int = 2) -> dict:
    """Write the corpus and return a manifest with the facts used to generate the evaluation set."""
    matches = load_matches(raw)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.md"):
        old.unlink()
    by_comp: dict[str, list[Match]] = defaultdict(list)
    for m in matches:
        by_comp[m.comp].append(m)
        (out / m.doc).write_text(match_doc(m), encoding="utf-8")

    manifest: dict = {"matches": [], "teams": [], "players": [], "competitions": []}
    for m in matches:
        manifest["matches"].append({
            "doc": m.doc, "title": m.title, "comp": m.comp, "date": m.date, "date_fr": date_fr(m.date),
            "stage": m.stage_fr,
            "home": team_fr(m.home), "away": team_fr(m.away), "home_score": m.home_score,
            "away_score": m.away_score, "score_line": score_line(m),
            "xg": {team_fr(t): xg_fr(v) for t, v in m.xg.items()},
            "goals": [{"scorer": g.scorer, "team": team_fr(g.team), "minute": g.minute + 1, "kind": g.kind}
                      for g in m.goals],
            "winner": team_fr(m.winner()) if m.winner() else None,
            "stage_key": STAGE_FR.get(m.stage, m.stage), "halftime": list(halftime(m)),
            "subs": [{"minute": mi + 1, "off": off, "on": on, "team": team_fr(t)} for mi, _, off, on, t in m.subs],
            "cards": [{"minute": _minute_of_card(c[0]), "player": c[1], "team": team_fr(c[2]),
                       "card": CARD_FR.get(c[3], c[3])} for c in m.cards],
            "xg_half": {team_fr(t): [xg_fr(v.get(1, 0.0)), xg_fr(v.get(2, 0.0))] for t, v in m.xg_period.items()},
            "players": sorted(m.players), "full_names": m.full_names,
        })

    for comp, ms in by_comp.items():
        stats: dict[tuple[str, str], dict] = {}
        for m in ms:
            for p, s in m.players.items():
                key = (p, s["team"])
                agg = stats.setdefault(key, {"team": s["team"], "matches": 0, "starts": 0, "goals": 0, "pens": 0,
                                             "xg": 0.0, "shots": 0, "assists": 0, "goal_lines": []})
                agg.setdefault("full_name", m.full_names.get(p))
                agg["matches"] += 1
                agg["starts"] += p in m.starters.get(s["team"], [])
                for k in ("goals", "pens", "xg", "shots", "assists"):
                    agg[k] += s[k]
            for g in m.goals:
                if g.kind != "contre son camp" and (g.scorer, g.team) in stats:
                    opp = m.away if g.team == m.home else m.home
                    extra = " (penalty)" if g.kind == "penalty" else ""
                    stats[(g.scorer, g.team)]["goal_lines"].append(
                        f"contre {art(team_fr(opp))} à la {g.minute + 1}e minute{extra} ({m.stage_fr}, "
                        f"{date_fr(m.date)})")
        teams = sorted({m.home for m in ms} | {m.away for m in ms})
        if comp.startswith("Ligue 1"):
            teams = ["Paris Saint-Germain"]
        for team in teams:
            tms = [m for m in ms if team in (m.home, m.away)]
            scorers = sorted(((p, s["goals"]) for (p, t), s in stats.items() if t == team and s["goals"]),
                             key=lambda x: (-x[1], x[0]))
            doc = f"equipe-{slug(team)}-{slug(comp)}.md"
            (out / doc).write_text(team_doc(team, comp, tms, scorers), encoding="utf-8")
            r = _team_record(team, tms)
            manifest["teams"].append({"doc": doc, "team": team_fr(team), "comp": comp, **r,
                                      "xg": xg_fr(r["xg"]), "xga": xg_fr(r["xga"]),
                                      "top_scorer": scorers[0] if scorers else None})
        notable = sorted(((p, s) for p, s in stats.items() if s["goals"] >= min_player_goals),
                         key=lambda x: (-x[1]["goals"], x[0][0]))
        for (p, team), s in notable:
            doc = f"joueur-{slug(p)}-{slug(comp)}.md"
            (out / doc).write_text(player_doc(p, comp, s), encoding="utf-8")
            manifest["players"].append({"doc": doc, "player": p, "team": team_fr(team), "comp": comp,
                                        "goals": s["goals"], "xg": xg_fr(s["xg"]), "shots": s["shots"],
                                        "matches": s["matches"], "assists": s["assists"], "pens": s["pens"],
                                        "full_name": s.get("full_name")})
        top = [(p, t, s["goals"], s["xg"]) for (p, t), s in notable[:10]]
        doc = f"competition-{slug(comp)}.md"
        (out / doc).write_text(competition_doc(comp, ms, top), encoding="utf-8")
        manifest["competitions"].append({"doc": doc, "comp": comp, "n_matches": len(ms),
                                         "goals": sum(m.home_score + m.away_score for m in ms)})
    (out.parent / "entities.json").write_text(
        json.dumps(build_entities(manifest), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


PARTICLES = {"de", "di", "da", "van", "von", "dos", "del", "der", "le", "la", "el", "ben", "do", "du", "mac"}


def build_entities(manifest: dict) -> dict:
    """Lexicon for the query analyzer: canonical names (as written in the corpus) and their aliases.

    Players: everyone who scored, assisted, was substituted or has a player document (display name, full
    StatsBomb name, last name when it is unambiguous). Teams: corpus name + TEAM_ALIASES + English name.
    """
    players: dict[str, set[str]] = defaultdict(set)
    for m in manifest["matches"]:
        names = {g["scorer"] for g in m["goals"]} | {x["on"] for x in m["subs"]} | {x["off"] for x in m["subs"]}
        for n in names:
            players[n].add(n)
            full = m["full_names"].get(n)
            if full and full != n:
                players[n].add(full)
    for p in manifest["players"]:
        players[p["player"]].add(p["player"])
        if p.get("full_name"):
            players[p["player"]].add(p["full_name"])
    last: dict[str, set[str]] = defaultdict(set)
    for n in players:
        parts = n.split()
        if len(parts) > 1:
            # "Di María", "Van Dijk", "De Bruyne": the particle belongs to the last name
            key = " ".join(parts[-2:]) if len(parts) > 2 and parts[-2].lower() in PARTICLES else parts[-1]
            last[key].add(n)
    for ln, owners in last.items():
        if len(owners) == 1 and len(ln) >= 4:
            players[next(iter(owners))].add(ln)
    teams: dict[str, list[str]] = {}
    eng = {v: k for k, v in TEAM_FR.items()}
    for t in sorted({m["home"] for m in manifest["matches"]} | {m["away"] for m in manifest["matches"]}):
        al = list(TEAM_ALIASES.get(t, []))
        if t in eng and eng[t] != t:
            al.append(eng[t])
        teams[t] = sorted(set(al))
    return {
        "players": {n: sorted(a - {n}) for n, a in sorted(players.items())},
        "teams": teams,
        "competitions": {c: COMP_ALIASES[c] for c in COMP_SEASON},
    }
