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
    cards: list[tuple[str, str, str, str]] = field(default_factory=list)  # (time, player, team, card)
    shootout: dict | None = None
    players: dict = field(default_factory=dict)  # player -> per-match stats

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
    for t in (home, away):
        m.xg[t], m.shots[t], m.on_target[t] = 0.0, 0, 0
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
                m.cards.append((c.get("time", ""), names[p["player_id"]], team, c["card_type"]))
    m.goals.sort(key=lambda g: (g.period, g.minute))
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


def match_doc(m: Match) -> str:
    h, a = team_fr(m.home), team_fr(m.away)
    head = f"Match {m.title} · {m.comp} · {m.stage_fr} · {date_fr(m.date)}"
    lines = [f"# {head}", "", "## Résumé du match"]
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
    if m.cards:
        lines += ["", "## Cartons"]
        for time, player, team, card in m.cards:
            minute = int(time.split(":")[0]) + 1 if time else None
            when = f" à la {minute}e minute" if minute else ""
            lines.append(f"{CARD_FR.get(card, card).capitalize()} pour {player} ({team_fr(team)}){when}.")
    lines += ["", "## Titulaires"]
    for t in (m.home, m.away):
        lines.append(f"Titulaires côté {team_fr(t)} contre {team_fr(m.away if t == m.home else m.home)} : "
                     f"{', '.join(m.starters.get(t, []))}.")
    lines += ["", f"_{ATTRIBUTION}_", ""]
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
    lines = [f"# {t} · {comp}", "", f"## Bilan de {t} en {comp}"]
    lines.append(f"{t} a joué {plural(r['j'], 'match', 'matchs')} en {comp} : {plural(r['v'], 'victoire')}, "
                 f"{plural(r['n'], 'nul')} et {plural(r['d'], 'défaite')} "
                 f"(après prolongations, hors tirs au but).")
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
    lines += ["", f"_{ATTRIBUTION}_", ""]
    return "\n".join(lines)


def player_doc(player: str, comp: str, s: dict) -> str:
    t = team_fr(s["team"])
    lines = [f"# {player} · {comp}", "", f"## Matchs joués par {player} en {comp}"]
    played = plural(s["matches"], "match", "matchs")
    lines.append(f"{player} ({t}) a joué {played} en {comp}, dont {s['starts']} comme titulaire.")
    pen = f", dont {s['pens']} sur penalty" if s["pens"] else ""
    lines += ["", f"## Buts marqués par {player} en {comp}"]
    lines.append(f"{player} a marqué {plural(s['goals'], 'but')} en {comp}{pen} (hors tirs au but).")
    lines += ["", f"## xG de {player} en {comp}"]
    lines.append(f"{player} totalise {xg_fr(s['xg'])} xG en {comp}, pour {plural(s['shots'], 'tir')}.")
    lines += ["", f"## Passes décisives de {player} en {comp}"]
    lines.append(f"{player} a délivré {plural(s['assists'], 'passe décisive', 'passes décisives')} en {comp}.")
    if s["goal_lines"]:
        lines += ["", f"## Liste des buts de {player} en {comp}"]
        lines += [f"{gl}." for gl in s["goal_lines"]]
    lines += ["", f"_{ATTRIBUTION}_", ""]
    return "\n".join(lines)


def competition_doc(comp: str, ms: list[Match], top: list[tuple[str, str, int, float]]) -> str:
    lines = [f"# {comp} · vue d'ensemble", "", f"## Couverture des données {comp}"]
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
    lines += ["", f"## Meilleurs buteurs {comp}"]
    for rank, (p, team, g, xg) in enumerate(top, start=1):
        lines.append(f"{rank}. {p} ({team_fr(team)}) : {plural(g, 'but')} pour {xg_fr(xg)} xG en {comp}.")
    lines += ["", f"_{ATTRIBUTION}_", ""]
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
        })

    for comp, ms in by_comp.items():
        stats: dict[tuple[str, str], dict] = {}
        for m in ms:
            for p, s in m.players.items():
                key = (p, s["team"])
                agg = stats.setdefault(key, {"team": s["team"], "matches": 0, "starts": 0, "goals": 0, "pens": 0,
                                             "xg": 0.0, "shots": 0, "assists": 0, "goal_lines": []})
                agg["matches"] += 1
                agg["starts"] += p in m.starters.get(s["team"], [])
                for k in ("goals", "pens", "xg", "shots", "assists"):
                    agg[k] += s[k]
            for g in m.goals:
                if g.kind != "contre son camp" and (g.scorer, g.team) in stats:
                    opp = m.away if g.team == m.home else m.home
                    extra = " (penalty)" if g.kind == "penalty" else ""
                    stats[(g.scorer, g.team)]["goal_lines"].append(
                        f"But contre {team_fr(opp)} à la {g.minute + 1}e minute{extra}, {m.stage_fr}, "
                        f"le {date_fr(m.date)}")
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
                                        "matches": s["matches"], "assists": s["assists"]})
        top = [(p, t, s["goals"], s["xg"]) for (p, t), s in notable[:10]]
        doc = f"competition-{slug(comp)}.md"
        (out / doc).write_text(competition_doc(comp, ms, top), encoding="utf-8")
        manifest["competitions"].append({"doc": doc, "comp": comp, "n_matches": len(ms),
                                         "goals": sum(m.home_score + m.away_score for m in ms)})
    return manifest
