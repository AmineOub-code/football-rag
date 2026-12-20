"""End-to-end on the committed corpus: grounded answers with verbatim citations, or refusal."""
from football_rag.pipeline import CORPUS_DIR


def test_corpus_is_committed():
    docs = list(CORPUS_DIR.glob("*.md"))
    assert len(docs) >= 300
    assert all("StatsBomb Open Data" in d.read_text(encoding="utf-8") for d in docs[:20])


def test_answer_is_grounded_and_cited(rag):
    ans = rag.ask("Qui a remporté la Coupe du monde 2022 ?")
    assert ans.status == "grounded"
    assert "Argentine" in ans.answer
    by_id = {c.id: c for c in rag.chunks}
    assert ans.citations and all(c.quote in by_id[c.chunk_id].text for c in ans.citations)


def test_player_total(rag):
    ans = rag.ask("Combien de buts Kylian Mbappé a-t-il marqués en Coupe du monde 2022 ?")
    assert ans.status == "grounded" and "8 buts" in ans.answer


def test_out_of_scope_is_refused(rag):
    for q in ["Quel est le salaire de Kylian Mbappé ?", "Qui a remporté le Ballon d'or 2022 ?"]:
        assert rag.ask(q).status == "refused", q
