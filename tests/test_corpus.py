"""The corpus generator on a tiny synthetic StatsBomb match: every sentence must come from the data."""
import json

from football_rag.corpus import art, build_corpus, de, plural, score_line, slug, xg_fr
from football_rag.meta import split_front_matter

HOME, AWAY = {"id": 1, "name": "Argentina"}, {"id": 2, "name": "France"}


def _shot(i, team, player, minute, outcome, xg, period=2, penalty=False, key_pass=None):
    return {"id": f"s{i}", "type": {"name": "Shot"}, "team": team, "player": player, "minute": minute,
            "period": period, "shot": {"statsbomb_xg": xg, "outcome": {"name": outcome},
                                       "type": {"name": "Penalty" if penalty else "Open Play"},
                                       **({"key_pass_id": key_pass} if key_pass else {})}}


def _write_fixture(raw):
    (raw / "matches").mkdir(parents=True)
    (raw / "events").mkdir()
    (raw / "lineups").mkdir()
    match = {"match_id": 99, "match_date": "2022-12-18", "competition_stage": {"name": "Final"}, "match_week": 7,
             "home_team": {"home_team_id": 1, "home_team_name": "Argentina", "home_team_group": None},
             "away_team": {"away_team_id": 2, "away_team_name": "France"}, "home_score": 1, "away_score": 1,
             "stadium": {"name": "Lusail Stadium", "country": {"name": "Qatar"}}, "referee": {"name": "Ref"}}
    for comp, season in [(7, 108), (7, 235), (55, 282)]:
        (raw / "matches" / f"{comp}_{season}.json").write_text("[]")
    (raw / "matches" / "43_106.json").write_text(json.dumps([match]))
    messi, mbappe, di_maria = ({"id": 10, "name": "Lionel Andrés Messi Cuccittini"},
                               {"id": 7, "name": "Kylian Mbappé Lottin"}, {"id": 11, "name": "Ángel Di María"})
    events = [
        {"id": "p1", "type": {"name": "Pass"}, "team": HOME, "player": di_maria, "minute": 20, "period": 1,
         "pass": {"goal_assist": True}},
        _shot(1, HOME, messi, 22, "Goal", 0.3, period=1, key_pass="p1"),
        _shot(2, {"id": 2, "name": "France national team"}, mbappe, 79, "Goal", 0.79, penalty=True),
        _shot(3, AWAY, mbappe, 85, "Off T", 0.05),
        {"id": "sub1", "type": {"name": "Substitution"}, "team": AWAY, "player": mbappe, "minute": 90, "period": 2,
         "substitution": {"replacement": {"id": 9, "name": "Olivier Giroud"}}},
        _shot(4, HOME, messi, 0, "Goal", 0.78, period=5, penalty=True),  # shoot-out: not a goal, not xG
        _shot(5, AWAY, mbappe, 0, "Saved", 0.78, period=5, penalty=True),
    ]
    (raw / "events" / "99.json").write_text(json.dumps(events))
    lineups = [
        {"team_id": 1, "team_name": "Argentina", "lineup": [
            {"player_id": 10, "player_name": "Lionel Andrés Messi Cuccittini", "player_nickname": "Lionel Messi",
             "cards": [{"time": "12:30", "card_type": "Yellow Card", "period": 1}],
             "positions": [{"start_reason": "Starting XI"}]},
            {"player_id": 11, "player_name": "Ángel Di María", "player_nickname": None, "cards": [],
             "positions": [{"start_reason": "Starting XI"}]}]},
        {"team_id": 2, "team_name": "France", "lineup": [
            {"player_id": 7, "player_name": "Kylian Mbappé Lottin", "player_nickname": "Kylian Mbappé", "cards": [],
             "positions": [{"start_reason": "Starting XI"}]},
            {"player_id": 9, "player_name": "Olivier Giroud", "player_nickname": None, "cards": [],
             "positions": [{"start_reason": "Substitution - On"}]}]},
    ]
    (raw / "lineups" / "99.json").write_text(json.dumps(lineups))


def test_build_corpus_from_raw_statsbomb(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "corpus"
    _write_fixture(raw)
    manifest = build_corpus(raw, out, min_player_goals=1)
    doc = (out / "match-2022-12-18-argentina-france.md").read_text(encoding="utf-8")
    assert "Argentine 1 - 1 France, Argentine vainqueur aux tirs au but (1 - 0)" in doc
    assert "Lionel Messi a marqué pour Argentine à la 23e minute, passe décisive de Ángel Di María." in doc
    # the event says "France national team": goals are attributed by team id, not by name
    assert "Kylian Mbappé a marqué pour France à la 80e minute, sur penalty." in doc
    assert "Argentine : 0,30 xG, 1 tir dont 1 cadré." in doc  # shoot-out excluded
    assert "France : 0,84 xG, 2 tirs dont 1 cadré." in doc
    assert "StatsBomb Open Data" in doc
    # natural narrative, half-time, xG per half and minute-by-minute timeline, all computed from the events
    assert "Après un match nul 1 partout, l'Argentine l'a emporté aux tirs au but face à la France (1 - 0)." in doc
    assert "À la mi-temps du match Argentine - France, le score était de 1 - 0." in doc
    assert "Argentine : 0,30 xG en première période, 0,00 xG en seconde période." in doc
    assert "13e : carton jaune pour Lionel Messi (Argentine)." in doc
    assert "91e : Olivier Giroud remplace Kylian Mbappé (France)." in doc
    # front matter: metadata for filtering, never indexed as text
    meta, body = split_front_matter(doc)
    assert meta["type"] == "match" and meta["competition"] == "Coupe du monde 2022" and meta["stage"] == "Finale"
    assert meta["teams"] == ["Argentine", "France"] and meta["date"] == "2022-12-18" and meta["season"] == "2022"
    assert "Mondial" in meta["aliases"] and "les Bleus" in meta["aliases"]
    assert body.startswith("# Match Argentine - France")
    entities = json.loads((tmp_path / "entities.json").read_text(encoding="utf-8"))
    assert "Lionel Andrés Messi Cuccittini" in entities["players"]["Lionel Messi"]
    assert "Messi" in entities["players"]["Lionel Messi"] and "PSG" in entities["teams"].get("Paris Saint-Germain",
                                                                                              ["PSG"])
    comp = (out / "competition-coupe-du-monde-2022.md").read_text(encoding="utf-8")
    assert "Argentine a remporté la Coupe du monde 2022 en battant France en finale." in comp
    assert {p["player"] for p in manifest["players"]} == {"Lionel Messi", "Kylian Mbappé"}


def test_formatting_helpers():
    assert xg_fr(4.2345) == "4,23"
    assert plural(1, "but") == "1 but" and plural(0, "victoire") == "0 victoire" and plural(3, "but") == "3 buts"
    assert slug("Saint-Étienne") == "saint-etienne"
    assert callable(score_line)
    assert art("France") == "la France" and art("Argentine") == "l'Argentine" and art("Maroc") == "le Maroc"
    assert art("Pays-Bas") == "les Pays-Bas" and art("Lens") == "Lens" and art("Espagne") == "l'Espagne"
    assert de("Maroc") == "du Maroc" and de("Pays-Bas") == "des Pays-Bas" and de("France") == "de la France"
