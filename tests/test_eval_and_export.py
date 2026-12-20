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


def test_demo_data_matches_python_chunks(rag):
    js = (ROOT / "demo" / "football-rag-data.js").read_text(encoding="utf-8")
    data = json.loads(js.split("window.FRAG_DATA = ", 1)[1].rstrip().rstrip(";"))
    assert len(js.encode()) < 500_000
    assert len(data["chunks"]) == len(rag.chunks)
    for (doc_i, tail, body), c in zip(data["chunks"], rag.chunks, strict=True):
        section = data["titles"][doc_i] + (" > " + tail if tail else "")
        assert data["docs"][doc_i] == c.doc and section + "\n" + body == c.text
