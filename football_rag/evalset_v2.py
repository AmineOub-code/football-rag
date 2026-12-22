"""Evaluation set v2: the v1 questions + natural, paraphrased, slang, comparison and temporal questions.

v1 used fixed templates whose wording matched the corpus. v2 asks the same facts the way people do: nicknames
("les Bleus", "PSG", "OM"), last names without accents ("mbappe"), slang ("pions", "planté"), competition
nicknames ("Mondial", "Euro", "L1 21/22"), comparisons between two players or teams, temporal questions (date,
minute, half-time score, substitutions) and more out-of-scope traps (seasons and competitions not covered).
Every expected answer string is computed from the data and checked against the text of the expected document.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .analyzer import fold
from .corpus import art, plural
from .meta import split_front_matter

UNANSWERABLE_V2 = [
    "Combien de buts Kylian Mbappé a-t-il marqués en Ligue des champions ?",
    "Qui a gagné l'Euro 2020 ?",
    "Quel est le score de Real Madrid - Barcelone ?",
    "Combien de buts Lionel Messi a-t-il marqués au Mondial 2018 ?",
    "Quel est le salaire de Neymar au PSG ?",
    "Qui entraîne l'équipe de France ?",
    "Quelle est la capacité du Parc des Princes ?",
    "Qui a gagné la Ligue 1 2023/2024 ?",
    "Combien de buts Mbappé a-t-il marqués en Ligue 1 2023/2024 ?",
    "Combien de cartons jaunes en Premier League cette saison ?",
    "Quel est le classement FIFA du Maroc ?",
    "Qui a marqué lors de Lens - Lille ?",
    "Combien de buts Karim Benzema a-t-il marqués au Mondial 2022 ?",
    "Combien de buts Erling Haaland a-t-il marqués en Bundesliga ?",
    "Quand aura lieu la Coupe du monde 2026 ?",
    "Qui a gagné le Ballon d'or 2023 ?",
    "Combien de fois la France a-t-elle gagné la Coupe du monde dans son histoire ?",
    "Quel joueur du PSG a le plus gros salaire ?",
]


# nicknames people actually use in questions (a subset of TEAM_ALIASES)
COMMON_ALIASES = {"Paris Saint-Germain": ["PSG", "Paris"], "Marseille": ["OM"], "Lyon": ["OL"], "Lille": ["LOSC"],
                  "AS Monaco": ["Monaco"], "Stade de Reims": ["Reims"], "Stade Brestois": ["Brest"],
                  "Clermont Foot": ["Clermont"], "AC Ajaccio": ["Ajaccio"], "France": ["les Bleus"],
                  "Espagne": ["la Roja"], "Allemagne": ["la Mannschaft"], "Pays-Bas": ["la Hollande"],
                  "Brésil": ["la Seleção"], "Angleterre": ["England"], "États-Unis": ["USA"]}
# competition nicknames with the right French preposition
COMP_IN = {"Coupe du monde 2022": ["au Mondial", "au Mondial 2022", "à la Coupe du monde", "à la CDM"],
           "Euro 2024": ["à l'Euro", "au Championnat d'Europe", "à l'Euro 2024"],
           "Ligue 1 2021/2022": ["en Ligue 1 21/22", "en L1 2021-2022"],
           "Ligue 1 2022/2023": ["en Ligue 1 22/23", "en L1 2022-2023"]}

# held-out traps, written before any measurement on the held-out set
UNANSWERABLE_HOLDOUT = [
    "Combien de buts Cristiano Ronaldo a-t-il marqués en Serie A ?",
    "Qui a gagné la Coupe du monde 2014 ?",
    "Quel est le budget du PSG ?",
    "Combien de buts Neymar a-t-il marqués en Ligue des champions 2022 ?",
    "Qui a remporté l'Euro 2016 ?",
    "Quel est l'âge de Kylian Mbappé ?",
    "Qui est le sélectionneur de l'Argentine ?",
    "Combien de buts Mbappé a-t-il marqués en Ligue 1 2019/2020 ?",
    "Qui a marqué lors de Marseille - Lyon ?",
    "Quel est le score de Liverpool - Manchester City ?",
    "Combien de spectateurs au Parc des Princes pour PSG - OM ?",
    "Qui a gagné la Coupe de France 2022 ?",
]


def _alias(rng: random.Random, team: str) -> str:
    al = COMMON_ALIASES.get(team)
    return rng.choice(al) if al and rng.random() < 0.8 else team


def _comp_alias(rng: random.Random, comp: str) -> str:
    return rng.choice(COMP_IN[comp])


def _short(entities: dict, name: str) -> str:
    """The short name people use (last name), only if the analyzer can resolve it unambiguously."""
    al = [a for a in entities["players"].get(name, []) if len(a.split()) <= 2 and a in name and a != name]
    return min(al, key=len) if al else name


def build_eval_v2(manifest: dict, v1: list[dict], corpus_dir: Path, entities: dict, seed: int = 7,
                  unanswerable: list[str] | None = None, prefix: str = "v2q") -> list[dict]:
    """v1 questions (pass v1=[] to leave them out) + new questions drawn with `seed` + out-of-scope traps."""
    rng = random.Random(seed)

    def _last(name: str) -> str:
        return _short(entities, name)
    items: list[dict] = [dict(it, category=it["type"], version=1) for it in v1]
    texts = {p.name: split_front_matter(p.read_text(encoding="utf-8"))[1] for p in corpus_dir.glob("*.md")}

    def add(cat: str, question: str, targets: list[tuple[str, str]], keywords: list[str]) -> None:
        body = " ".join(fold(texts[doc]) for doc, _ in targets)
        # a keyword is a string, or a list of acceptable alternatives (the same fact worded differently)
        missing = [k for k in keywords if not any(fold(x) in body for x in ([k] if isinstance(k, str) else k))]
        assert targets and not missing, f"{question}: {missing} not in {[d for d, _ in targets]}"
        n = len(items) + 1
        items.append({"id": f"{prefix}{n:03d}", "type": cat, "category": cat, "version": 2, "question": question,
                      "answerable": True, "doc": targets[0][0], "section": targets[0][1],
                      "targets": [{"doc": d, "section": s} for d, s in targets], "keywords": keywords})

    matches = manifest["matches"]
    players = manifest["players"]
    teams = manifest["teams"]
    big = [m for m in matches if not m["comp"].startswith("Ligue 1")]
    l1 = [m for m in matches if m["comp"].startswith("Ligue 1")]

    def when(m: dict) -> str:
        return f"le {m['date_fr']}" if m["comp"].startswith("Ligue 1") else _comp_alias(rng, m["comp"])

    # --- scores asked with nicknames / slang
    tpl = ["Ça a donné quoi, {h} contre {a} {w} ?", "Résultat de la rencontre {h} - {a} {w} ?",
           "Comment s'est terminé {h} - {a} {w} ?", "{h} - {a} {w}, c'était combien ?"]
    for m in rng.sample(l1, 4) + rng.sample(big, 4):
        q = rng.choice(tpl).format(h=_alias(rng, m["home"]), a=_alias(rng, m["away"]), w=when(m))
        add("score_paraphrase", q, [(m["doc"], "Résumé du match")],
            [f"{m['home']} {m['home_score']} - {m['away_score']} {m['away']}"])

    # --- scorer, with nicknames
    single = []
    for m in matches:
        for team in (m["home"], m["away"]):
            gs = [g for g in m["goals"] if g["team"] == team]
            if len(gs) == 1 and gs[0]["kind"] != "contre son camp":
                single.append((m, team, gs[0]))
    for m, team, g in rng.sample(single, 6):
        opp = m["away"] if team == m["home"] else m["home"]
        q = rng.choice(["Qui a mis le but de {t} face à {o} {w} ?", "Le buteur de {t} contre {o} {w}, c'est qui ?",
                        "Qui a scoré pour {t} contre {o} {w} ?"]).format(t=_alias(rng, team), o=_alias(rng, opp),
                                                                       w=when(m))
        add("buteur_paraphrase", q, [(m["doc"], "Buts et buteurs")], [g["scorer"]])

    # --- player totals with slang and last names only
    for p in rng.sample(players, 8):
        q = rng.choice(["Combien de pions pour {n} {c} ?", "{n} a planté combien de buts {c} ?",
                        "{n}, combien de réalisations {c} ?", "Combien de goals a mis {n} {c} ?"])
        c = _comp_alias(rng, p["comp"])
        add("joueur_argot", q.format(n=_last(p["player"]), c=c), [(p["doc"], "Buts marqués par")],
            [plural(p["goals"], "but")])

    # --- lower case, no accents, no punctuation
    for p in rng.sample(players, 4):
        q = f"combien de buts {fold(p['player'])} {fold(p['comp'])}"
        add("sans_accent", q, [(p["doc"], "Buts marqués par")], [plural(p["goals"], "but")])
    for m in rng.sample(big, 2):
        q = f"score {fold(m['home'])} {fold(m['away'])} {fold(m['comp'])}"
        add("sans_accent", q, [(m["doc"], "Résumé du match")],
            [f"{m['home']} {m['home_score']} - {m['away_score']} {m['away']}"])

    # --- xG with other words
    for p in rng.sample(players, 3):
        c = _comp_alias(rng, p["comp"])
        add("xg_paraphrase", f"Combien de buts attendus pour {_last(p['player'])} {c} ?", [(p["doc"], "xG de")],
            [f"{p['xg']} xG"])
    for m in rng.sample(big, 2):
        t = rng.choice([m["home"], m["away"]])
        o = m["away"] if t == m["home"] else m["home"]
        add("xg_paraphrase", f"Expected goals de {_alias(rng, t)} contre {_alias(rng, o)} {when(m)} ?",
            [(m["doc"], "xG et tirs")], [f"{m['xg'][t]} xG"])

    # --- team record with nicknames
    for t in rng.sample([t for t in teams if not t["comp"].startswith("Ligue 1")], 4) + \
            [t for t in teams if t["comp"].startswith("Ligue 1")][:1]:
        c = _comp_alias(rng, t["comp"])
        q = rng.choice(["{t} a gagné combien de matchs {c} ?", "Combien de victoires pour {t} {c} ?",
                        "Le bilan de {t} {c} ?"]).format(t=_alias(rng, t["team"]), c=c)
        add("equipe_paraphrase", q, [(t["doc"], "Bilan de")],
            [[plural(t["v"], "victoire"), f"a remporté {t['v']} de ses", f"Victoires : {t['v']},"]])

    # --- temporal: opponent on a date, date of a final, minute of a goal, half-time score
    for m in rng.sample(l1, 3):
        opp = m["away"] if m["home"] == "Paris Saint-Germain" else m["home"]
        add("temporel", f"Contre qui le PSG a-t-il joué le {m['date_fr']} ?", [(m["doc"], "Résumé du match")],
            [opp])
    for m in [m for m in big if m["stage_key"] == "Finale"]:
        add("temporel", f"Quel jour s'est jouée la finale {'du Mondial' if 'monde' in m['comp'] else 'de l’Euro'} ?",
            [(m["doc"], "Résumé du match")], [m["date"]])
    for m, _team, g in rng.sample(single, 3):
        add("temporel", f"À quelle minute {g['scorer']} a-t-il marqué dans {m['home']} - {m['away']} {when(m)} ?",
            [(m["doc"], "Buts et buteurs")], [f"{g['minute']}e minute"])
    for m in rng.sample([m for m in big if sum(m["halftime"])], 2):
        add("temporel", f"Quel était le score à la pause de {m['home']} - {m['away']} {when(m)} ?",
            [(m["doc"], "Récit du match")], [f"le score était de {m['halftime'][0]} - {m['halftime'][1]}"])

    # --- substitutions and red cards (minute-by-minute timeline)
    for m in rng.sample([m for m in big if m["subs"]], 4):
        s = rng.choice(m["subs"])
        if sum(x["off"] == s["off"] for x in m["subs"]) > 1:
            continue
        add("deroule", f"Qui a remplacé {s['off']} pendant {m['home']} - {m['away']} {when(m)} ?",
            [(m["doc"], "Déroulé du match")], [f"{s['on']} remplace {s['off']}"])
    reds = [(m, c) for m in matches for c in m["cards"] if c["card"] == "carton rouge" and c["minute"]
            and sum(x["card"] == "carton rouge" for x in m["cards"]) == 1]
    for m, c in rng.sample(reds, min(2, len(reds))):
        add("deroule", f"Qui a été expulsé lors de {m['home']} - {m['away']} {when(m)} ?",
            [(m["doc"], "Déroulé du match")], [c["player"]])

    # --- comparisons (decomposed into one fact per entity)
    by_comp: dict[str, list[dict]] = {}
    for p in players:
        by_comp.setdefault(p["comp"], []).append(p)
    for comp in ("Coupe du monde 2022", "Euro 2024", "Ligue 1 2022/2023", "Coupe du monde 2022"):
        p1, p2 = rng.sample(by_comp[comp][:8], 2)
        c = _comp_alias(rng, comp)
        add("comparaison", f"Qui a marqué le plus de buts entre {_last(p1['player'])} et {_last(p2['player'])} {c} ?",
            [(p1["doc"], "Buts marqués par"), (p2["doc"], "Buts marqués par")],
            [f"{p1['player']} a marqué {plural(p1['goals'], 'but')}", f"{p2['player']} a marqué "
                                                                      f"{plural(p2['goals'], 'but')}"])
    big_teams = [t for t in teams if t["comp"] == "Coupe du monde 2022"]
    for _ in range(2):
        t1, t2 = rng.sample(big_teams, 2)
        add("comparaison", f"Qui a marqué le plus de buts au Mondial entre {_alias(rng, t1['team'])} et "
                           f"{_alias(rng, t2['team'])} ?",
            [(t1["doc"], "Buts marqués et encaissés"), (t2["doc"], "Buts marqués et encaissés")],
            [f"{t1['team']} a marqué {plural(t1['bp'], 'but')}", f"{t2['team']} a marqué {plural(t2['bp'], 'but')}"])
    for m in rng.sample([m for m in big if m["stage_key"] != "Phase de groupes"], 2):
        x = m["xg"]
        add("comparaison", f"Qui a dominé aux xG entre {art(m['home'])} et {art(m['away'])} en "
                           f"{m['stage_key'].lower()} {'du Mondial' if 'monde' in m['comp'] else 'de l’Euro'} ?",
            [(m["doc"], "Récit du match")], [f"({x[m['home']]})", f"({x[m['away']]})"])

    # --- competition-level facts
    for c in manifest["competitions"]:
        if c["comp"].startswith("Ligue 1"):
            continue
        where = "au Mondial" if "monde" in c["comp"] else "à l’Euro"
        add("competition", f"Combien de buts ont été marqués au total {where} ?",
            [(c["doc"], "Nombre de buts")], [f"{c['goals']} buts au total"])
    for c in manifest["competitions"]:
        winner = next((m["winner"] for m in matches if m["comp"] == c["comp"] and m["stage_key"] == "Finale"), None)
        if winner:
            q = ("Qui a été sacré champion du monde au Qatar ?" if "monde" in c["comp"]
                 else "Qui a été sacré champion d'Europe en 2024 ?")
            add("competition", q, [(c["doc"], "Vainqueur")], [winner])

    for q in (UNANSWERABLE_V2 if unanswerable is None else unanswerable):
        items.append({"id": f"{prefix}{len(items) + 1:03d}", "type": "hors_corpus_v2", "category": "hors_corpus_v2",
                      "version": 2, "question": q, "answerable": False, "doc": "", "section": "", "targets": [],
                      "keywords": []})
    return items


def without_seen(holdout: list[dict], dev: list[dict]) -> list[dict]:
    """Held-out questions that are not in the development set (some templates draw nothing at random)."""
    seen = {it["question"] for it in dev}
    return [it for it in holdout if it["question"] not in seen]


def write_eval_v2(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
