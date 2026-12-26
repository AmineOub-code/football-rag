"""Domain layer end to end on the real corpus: filters, decomposition, focus, refusal."""
import pytest

from football_rag.pipeline import build_pipeline
from football_rag.smart import FootballRAG


@pytest.fixture(scope="module")
def rag():
    return FootballRAG(build_pipeline())


def test_paraphrase_is_answered_with_the_right_source(rag):
    ans = rag.ask("Combien de pions a planté Mbappé au Mondial ?")
    assert ans.status == "grounded" and "8 buts" in ans.answer
    assert ans.citations[0].doc == "joueur-kylian-mbappe-coupe-du-monde-2022.md"


def test_filters_keep_only_compatible_documents(rag):
    hits = rag.retrieve("Ça a donné quoi, PSG contre l'OM le 17 avril 2022 ?")
    assert hits and all(h.chunk.meta["date"] == "2022-04-17" for h in hits)


def test_comparison_quotes_one_fact_per_player(rag):
    ans = rag.ask("Qui a marqué le plus de buts entre Mbappé et Messi au Mondial ?")
    assert ans.status == "grounded"
    assert "Kylian Mbappé a marqué 8 buts" in ans.answer and "Lionel Messi a marqué 7 buts" in ans.answer
    assert all(c.quote in ans.answer for c in ans.citations)


def test_focus_team_quotes_the_right_scorer(rag):
    ans = rag.ask("Qui a scoré pour le Canada contre la Croatie au Mondial 2022 ?")
    assert ans.status == "grounded" and "Alphonso Davies" in ans.answer and "pour Croatie" not in ans.answer


@pytest.mark.parametrize("question", [
    "Combien de buts Mbappé en Ligue 1 2023/2024 ?",  # season not covered: refuse, do not answer 2022/2023
    "Qui a marqué lors de Lens - Lille ?",  # no such match (the open data only has PSG in Ligue 1)
    "Quelle est la capacité du Parc des Princes ?",
])
def test_out_of_scope_is_refused(rag, question):
    assert rag.ask(question).status == "refused"


@pytest.mark.parametrize("question, first, absent", [
    ("Qui est le meilleur buteur de l'Euro 2024 ?", ["Cody Gakpo", "Harry Kane", "Jamal Musiala"], "Embolo"),
    ("Qui a marqué le plus de buts à la Coupe du monde 2022 ?", ["Kylian Mbappé (France) : 8 buts"], "Messi"),
    ("Quel joueur a planté le plus de pions au Mondial ?", ["Kylian Mbappé (France) : 8 buts"], "Messi"),
    ("Mbappé est-il le meilleur buteur du Mondial ?", ["Kylian Mbappé (France) : 8 buts"], "Messi"),
    ("Meilleur buteur du PSG en Ligue 1 2021/2022 ?", ["Kylian Mbappé (22 buts)"], "Bouanga"),
])
def test_top_scorer_comes_from_the_ranking(rag, question, first, absent):
    ans = rag.ask(question)
    assert ans.status == "grounded" and all(f in ans.answer for f in first) and absent not in ans.answer
    assert "Meilleurs buteurs" in ans.citations[0].section


@pytest.mark.parametrize("question", [
    "Qui est le meilleur buteur ?",  # which competition?
    "Qui est le meilleur buteur de Ligue 1 2021/2022 ?",  # only the matches of PSG are covered
    "Qui a marqué le plus de penaltys au Mondial ?",
    "Quelle équipe a marqué le plus de buts au Mondial ?",
    "Qui est le meilleur passeur du Mondial ?",
])
def test_rankings_that_the_corpus_does_not_contain_are_refused(rag, question):
    assert rag.ask(question).status == "refused"


@pytest.mark.parametrize("question, expected", [
    ("Contre qui la France a perdu en demi-finale de l'Euro ?", "Espagne 2 - 1 France"),
    ("Contre qui l'Argentine a gagné en finale du Mondial ?", "Argentine 3 - 3 France, Argentine vainqueur"),
])
def test_opponent_question_gives_the_result_of_the_match(rag, question, expected):
    ans = rag.ask(question)
    assert ans.status == "grounded" and expected in ans.answer
