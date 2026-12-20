"""Build the evaluation set automatically from the facts used to write the corpus.

Every expected answer comes from the data (manifest), never from memory. Questions use a few fixed French
templates plus a handful of paraphrases (type "paraphrase") to measure how much the lexical pipeline depends
on wording. Out-of-scope questions ask for facts the corpus does not contain: the only correct behaviour is to
refuse.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .corpus import plural, the

UNANSWERABLE = [
    "Quel est le salaire de Kylian Mbappé ?",
    "Combien de spectateurs ont assisté à la finale de la Coupe du monde 2022 ?",
    "Combien a coûté le transfert de Neymar au PSG ?",
    "Qui a remporté le Ballon d'or 2022 ?",
    "Quel âge a Lionel Messi ?",
    "Qui est l'entraîneur du Paris Saint-Germain ?",
    "Combien de buts Erling Haaland a-t-il marqués en Premier League ?",
    "Quel est le prix d'un billet pour le Parc des Princes ?",
    "Quelle météo faisait-il pendant le match France - Maroc ?",
    "Qui a gagné la Coupe du monde 2018 ?",
    "Quel est le score de PSG - Real Madrid en Ligue des champions ?",
    "Combien d'abonnés Instagram a Cristiano Ronaldo ?",
]


def _item(i: int, qtype: str, question: str, doc: str, section: str, keywords: list[str]) -> dict:
    return {"id": f"q{i:03d}", "type": qtype, "question": question, "answerable": True, "doc": doc,
            "section": section, "keywords": keywords}


def build_eval(manifest: dict, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []

    def add(qtype: str, question: str, doc: str, section: str, keywords: list[str]) -> None:
        items.append(_item(len(items) + 1, qtype, question, doc, section, keywords))

    matches = manifest["matches"]

    def which(m: dict) -> str:
        # the PSG meets each Ligue 1 opponent twice a season: the date identifies the match
        return f" du {m['date_fr']}" if m["comp"].startswith("Ligue 1") else f" ({m['comp']})"

    for m in rng.sample(matches, 8):
        add("score", f"Quel est le score du match {m['home']} - {m['away']}{which(m)} ?", m["doc"],
            "Résumé du match", [f"{m['home']} {m['home_score']} - {m['away_score']} {m['away']}"])
    # scorer questions only where the team scored exactly one (non own) goal: the expected name is unambiguous
    single = []
    for m in matches:
        for team in (m["home"], m["away"]):
            gs = [g for g in m["goals"] if g["team"] == team]
            if len(gs) == 1 and gs[0]["kind"] != "contre son camp":
                single.append((m, team, gs[0]))
    for m, team, g in rng.sample(single, 7):
        add("buteur", f"Qui a marqué pour {team} dans le match {m['home']} - {m['away']}{which(m)} ?",
            m["doc"], "Buts et buteurs", [g["scorer"]])
    for m in rng.sample(matches, 6):
        team = rng.choice([m["home"], m["away"]])
        add("xg", f"Combien d'xG pour {team} dans le match {m['home']} - {m['away']}{which(m)} ?", m["doc"],
            "xG et tirs", [f"{m['xg'][team]} xG"])
    for m in rng.sample([m for m in matches if not m["comp"].startswith("Ligue 1")], 5):
        add("date", f"À quelle date s'est joué le match {m['home']} - {m['away']} en {m['comp']} ?", m["doc"],
            "Résumé du match", [m["date"]])
    players = manifest["players"]
    for p in rng.sample(players, 7):
        add("joueur", f"Combien de buts {p['player']} a-t-il marqués en {p['comp']} ?", p["doc"],
            "Buts marqués par", [plural(p["goals"], "but")])
    for p in rng.sample(players, 4):
        add("joueur_xg", f"Quel est le total d'xG de {p['player']} en {p['comp']} ?", p["doc"],
            "xG de", [f"{p['xg']} xG"])
    for t in rng.sample(manifest["teams"], 5):
        add("equipe", f"Quel est le bilan de {t['team']} en {t['comp']} ?", t["doc"], "Bilan de",
            [plural(t["v"], "victoire")])
    for c in manifest["competitions"]:
        winner = next((m["winner"] for m in matches if m["comp"] == c["comp"] and m["stage"] == "Finale"), None)
        if winner:
            add("vainqueur", f"Qui a remporté {the(c['comp'])} ?", c["doc"], "Vainqueur", [winner])
    # paraphrases: same facts, different wording (no template word such as "score" or "marqué")
    for m in rng.sample(matches, 3):
        add("paraphrase", f"Comment s'est terminée la rencontre entre {m['home']} et {m['away']} "
            f"({m['comp']}) ?", m["doc"], "Résumé du match", [f"{m['home_score']} - {m['away_score']}"])
    for p in rng.sample(players, 3):
        add("paraphrase", f"{p['player']} : combien de réalisations en {p['comp']} ?", p["doc"],
            "Buts marqués par", [plural(p["goals"], "but")])

    for q in UNANSWERABLE:
        items.append({"id": f"q{len(items) + 1:03d}", "type": "hors_corpus", "question": q, "answerable": False,
                      "doc": "", "section": "", "keywords": []})
    return items


def write_eval(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
