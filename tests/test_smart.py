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
