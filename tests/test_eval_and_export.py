"""Evaluation set consistency, CLI and the demo export."""
import json

from grounded_rag.evaluation import load_dataset
from grounded_rag.text import fold

from football_rag.cli import main
from football_rag.pipeline import CORPUS_DIR, EVAL_PATH, ROOT


def test_eval_set_is_consistent_with_the_corpus():
    ds = load_dataset(EVAL_PATH)
    assert sum(d["answerable"] for d in ds) >= 40 and sum(not d["answerable"] for d in ds) >= 10
    for d in ds:
        if d["answerable"]:
            text = fold((CORPUS_DIR / d["doc"]).read_text(encoding="utf-8"))
            assert all(fold(k) in text for k in d["keywords"]), d["id"]  # expected answer is in its document


def test_cli_ask_json(capsys):
    main(["ask", "--json", "Qui a remporté l'Euro 2024 ?"])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "grounded" and "Espagne" in out["answer"]


def test_cli_eval_writes_report(tmp_path, capsys):
    report = tmp_path / "eval.md"
    main(["eval", "--out", str(report)])
    text = report.read_text(encoding="utf-8")
    assert "Recall@1" in text and "Réponses par type" in text
    assert json.loads(report.with_suffix(".json").read_text())["answers"]


def test_demo_data_matches_python_chunks():
    from football_rag.export import decode, demo_pipeline

    rag = demo_pipeline()
    js = (ROOT / "demo" / "football-rag-data.js").read_text(encoding="utf-8")
    data = json.loads(js.split("window.FRAG_DATA = ", 1)[1].rstrip().rstrip(";"))
    assert len(js.encode()) < 512_000  # 500 KiB budget for the portfolio page
    assert len(data["chunks"]) == len(rag.chunks)
    assert not any(c.section.endswith("Titulaires") for c in rag.chunks)  # demo profile
    titles = [decode(t, data["dict"]) for t in data["titles"]]
    for (doc_i, tail, body), c in zip(data["chunks"], rag.chunks, strict=True):
        tail, body = decode(tail, data["dict"]), decode(body, data["dict"])
        section = titles[doc_i] + (" > " + tail if tail else "")
        assert data["docs"][doc_i] == c.doc and section + "\n" + body == c.text
    # compact metadata and analyzer rules shipped for the browser port
    assert len(data["meta"]) == len(data["docs"]) and data["analyzer"]["rules"]
    assert set(data["analyzer"]["subquestions"]) and data["comps"][:2] == ["Ligue 1 2021/2022", "Ligue 1 2022/2023"]


def test_eval_v2_sets_are_consistent_with_the_corpus():
    from football_rag.meta import split_front_matter

    for name in ("qa_v2.jsonl", "qa_v2_holdout.jsonl"):
        ds = load_dataset(EVAL_PATH.parent / name)
        new = [d for d in ds if d.get("version") == 2]
        assert sum(d["answerable"] for d in new) >= 55 and sum(not d["answerable"] for d in new) >= 12
        for d in new:
            for t in d["targets"]:
                assert (CORPUS_DIR / t["doc"]).exists(), d["id"]
            body = " ".join(fold(split_front_matter((CORPUS_DIR / t["doc"]).read_text(encoding="utf-8"))[1])
                            for t in d["targets"])
            for k in d["keywords"]:  # every expected answer (or one of its wordings) is in the expected documents
                assert any(fold(x) in body for x in ([k] if isinstance(k, str) else k)), d["id"]


def test_holdout_shares_no_question_with_the_development_sets():
    from football_rag.evalset_v2 import without_seen

    def questions(name):
        return {" ".join(fold(d["question"]).split()) for d in load_dataset(EVAL_PATH.parent / name)}

    assert not questions("qa_v2_holdout.jsonl") & (questions("qa_v2.jsonl") | questions("qa.jsonl"))
    assert without_seen([{"question": "a"}, {"question": "b"}], [{"question": "a"}]) == [{"question": "b"}]


def test_cli_eval_v2_writes_report(tmp_path, capsys):
    report = tmp_path / "eval_v2.md"
    main(["eval-v2", "--out", str(report)])
    text = report.read_text(encoding="utf-8")
    assert "Jeu réservé" in text and "avant" in text and "après" in text
    data = json.loads(report.with_suffix(".json").read_text())
    assert data["holdout"]["variants"]["après"]["v2"]["answer_accuracy"] > \
        data["holdout"]["variants"]["avant"]["v2"]["answer_accuracy"]
