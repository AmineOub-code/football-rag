"""Query analyzer: aliases, filters, rewriting into corpus vocabulary, scope, comparisons."""
import pytest

from football_rag.analyzer import Lexicon, analyze, expand_query, extract_filters


@pytest.fixture(scope="module")
def lex():
    return Lexicon.load()


def test_slang_nicknames_and_competition_aliases(lex):
    a = analyze("Combien de pions a planté Mbappé au Mondial ?", lex)
    assert a.canonical == "Combien de buts a marqué Kylian Mbappé au Coupe du monde 2022 ?"
    assert a.players == ["Kylian Mbappé"] and a.competitions == ["Coupe du monde 2022"]
    assert a.doc_type == "player"


def test_team_nicknames_and_dates(lex):
    f = extract_filters("Ça a donné quoi, PSG contre l'OM le 17 avril 2022 ?", lex)
    assert f["teams"] == ["Paris Saint-Germain", "Marseille"]
    assert f["date"] == "2022-04-17" and f["doc_type"] == "match"
    assert extract_filters("les Bleus à l'Euro", lex)["teams"] == ["France"]
    assert extract_filters("match du 01/12/2021", lex)["date"] == "2021-12-01"


def test_seasons_and_stages(lex):
    assert extract_filters("Messi en L1 22/23", lex)["competitions"] == ["Ligue 1 2022/2023"]
    assert extract_filters("Messi en Ligue 1", lex)["competitions"] == ["Ligue 1 2021/2022", "Ligue 1 2022/2023"]
    assert extract_filters("la demi-finale du Mondial", lex)["stage"] == "Demi-finales"
    assert extract_filters("la petite finale du Mondial", lex)["stage"] == "Match pour la troisième place"
    assert extract_filters("la finale de l'Euro", lex)["stage"] == "Finale"


def test_accents_and_case_do_not_matter(lex):
    a = analyze("combien de buts mbappe coupe du monde", lex)
    assert a.players == ["Kylian Mbappé"] and a.competitions == ["Coupe du monde 2022"]


@pytest.mark.parametrize("question", [
    "Combien de buts Mbappé a-t-il marqués en Ligue des champions ?",
    "Qui a gagné l'Euro 2020 ?",
    "Combien de buts Messi au Mondial 2018 ?",
    "Combien de buts Mbappé en Ligue 1 2023/2024 ?",
    "Quel est le salaire de Neymar ?",
])
def test_out_of_scope_is_detected(lex, question):
    assert analyze(question, lex).out_of_scope


def test_in_scope_is_not_flagged(lex):
    for q in ["Qui a remporté la Coupe du monde 2022 ?", "Score de PSG - Lens le 15 avril 2023 ?",
              "Combien de buts Messi en Ligue 1 2021/2022 ?"]:
        assert analyze(q, lex).out_of_scope is None, q


def test_comparison_and_focus_team(lex):
    a = analyze("Qui a marqué le plus de buts entre Mbappé et Messi au Mondial ?", lex)
    assert a.comparison == {"kind": "player", "entities": ["Kylian Mbappé", "Lionel Messi"], "metric": "buts"}
    b = analyze("Qui a scoré pour le Canada contre la Croatie au Mondial ?", lex)
    assert b.focus_team == "Canada" and b.comparison is None


def test_expand_query_puts_the_rewrite_first(lex):
    q = "Combien de pions pour Mbappé au Mondial ?"
    variants = expand_query(q, lex)
    assert variants[0].startswith("Combien de buts pour Kylian Mbappé") and variants[-1] == q
