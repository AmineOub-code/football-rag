"""Ligne de commande : football-rag build | ask | search | eval | export-demo."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from grounded_rag.embeddings import make_embedder
from grounded_rag.evaluation import answer_metrics, load_dataset, retrieval_metrics
from grounded_rag.llm import make_llm
from grounded_rag.retriever import HybridRetriever
from grounded_rag.text import fold

from .pipeline import CORPUS_DIR, EVAL_PATH, ROOT, build_pipeline, load_config

ICON = {"grounded": "✔", "refused": "∅", "unverified": "⚠"}
REFUSAL = "Je ne trouve pas la réponse dans le corpus : je préfère ne rien affirmer plutôt qu'inventer."


def _print_answer(ans) -> None:
    text = ans.answer if ans.status == "grounded" else REFUSAL
    print(f"\n{ICON[ans.status]} [{ans.status}] {text}\n")
    for i, c in enumerate(ans.citations, 1):
        print(f"  [{i}] {c.doc} · {c.section}\n      « {c.quote} »")
    print()


def cmd_build(args, cfg) -> None:
    from .corpus import build_corpus, download
    from .evalset import build_eval, write_eval

    raw = Path(args.raw)
    if not (raw / "matches").exists() or args.download:
        print(f"Téléchargement de StatsBomb Open Data vers {raw} (~540 Mo, mis en cache)…")
        download(raw)
    t0 = time.perf_counter()
    manifest = build_corpus(raw, Path(args.out))
    items = build_eval(manifest)
    write_eval(items, Path(args.eval_out))
    from .evalset_v2 import UNANSWERABLE_HOLDOUT, build_eval_v2, without_seen, write_eval_v2

    entities = json.loads((Path(args.out).parent / "entities.json").read_text(encoding="utf-8"))
    eval_dir = Path(args.eval_out).parent
    dev = build_eval_v2(manifest, items, Path(args.out), entities)
    write_eval_v2(dev, eval_dir / "qa_v2.jsonl")
    holdout = build_eval_v2(manifest, [], Path(args.out), entities, seed=2027, unanswerable=UNANSWERABLE_HOLDOUT,
                            prefix="ho")
    write_eval_v2(without_seen(holdout, dev), eval_dir / "qa_v2_holdout.jsonl")
    n_docs = len(list(Path(args.out).glob("*.md")))
    print(f"{n_docs} documents écrits dans {args.out} en {time.perf_counter() - t0:.1f} s · "
          f"{len(items)} questions d'évaluation dans {args.eval_out}")


def cmd_ask(args, cfg) -> None:
    rag = build_pipeline(cfg) if args.raw else _smart(cfg)
    if not args.raw and args.question and not args.json:
        a = rag.analyze(args.question)
        print(f"Question réécrite : {a.canonical}\nFiltres : {a.filters() or 'aucun'}")
    if args.question and args.json:
        print(json.dumps(rag.ask(args.question).to_dict(), ensure_ascii=False, indent=2))
    elif args.question:
        _print_answer(rag.ask(args.question))
    else:
        base = rag if args.raw else rag.rag
        print(f"{len(base.chunks)} passages indexés en {base.index_seconds:.2f} s. Ligne vide pour quitter.")
        for line in sys.stdin:
            if not line.strip():
                break
            _print_answer(rag.ask(line.strip()))


def cmd_search(args, cfg) -> None:
    rag = build_pipeline(cfg) if args.raw else _smart(cfg)
    for rank, h in enumerate(rag.retrieve(args.question, args.k), 1):
        print(f"{rank}. {h.score:6.2f}  {h.chunk.doc} · {h.chunk.section}")


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def _answer_ok(item: dict, status: str, answer: str) -> bool:
    if not item["answerable"]:
        return status != "grounded"
    return status == "grounded" and all(fold(k) in fold(answer) for k in item["keywords"])


def cmd_eval(args, cfg) -> None:
    ds = load_dataset(args.dataset)
    rag = build_pipeline(cfg)
    k = cfg["retrieval"]["top_k"]
    n_ans, n_un = sum(d["answerable"] for d in ds), sum(not d["answerable"] for d in ds)
    lines = [
        "# Rapport d'évaluation (hors ligne)", "",
        f"- Corpus : {len(list(Path(cfg['corpus']).glob('*.md')))} documents, {len(rag.chunks)} passages · "
        f"jeu de test : `{Path(args.dataset).name}` ({n_ans} questions avec réponse, {n_un} hors corpus)",
        f"- Recherche par défaut : `{cfg['retrieval']['mode']}` · réponse : `{rag.llm.name}` "
        f"(seuil d'abstention {cfg['llm'].get('min_coverage')}) · top_k = {k}",
        f"- Machine : {platform.processor() or platform.machine()}, Python {platform.python_version()}", "",
        "## Recherche", "", f"| Mode | Recall@1 | Recall@3 | Recall@{k} | MRR |", "|---|---|---|---|---|",
    ]
    out: dict = {"retrieval": {}, "answers": {}}
    modes = ["bm25", "dense", "hybrid"] if args.compare else [cfg["retrieval"]["mode"]]
    for mode in modes:
        r = HybridRetriever(rag.chunks, make_embedder(cfg["embedder"]), mode, cfg["retrieval"]["rrf_k"])
        m = retrieval_metrics(r, ds, k)
        out["retrieval"][mode] = m
        a = m["all"]
        lines.append(f"| {mode} | {_pct(a['recall@1'])} | {_pct(a['recall@3'])} | {_pct(a[f'recall@{k}'])} | "
                     f"{a['mrr']:.3f} |")
    lines += ["", "## Réponses", "",
              "| Seuil | Réponses correctes | Refus à tort | Réponse fausse | Refus corrects (hors corpus) | "
              "Latence médiane |", "|---|---|---|---|---|---|"]
    idf = rag.retriever.bm25.idf_map()
    thresholds = args.sweep or [cfg["llm"].get("min_coverage")]
    if cfg["llm"]["kind"] != "extractive":
        thresholds = [None]
    for th in thresholds:
        llm_cfg = dict(cfg["llm"], **({"min_coverage": th} if th is not None else {}))
        llm = make_llm(llm_cfg, idf=idf)
        a = answer_metrics(rag.retriever, llm, ds, k)
        label = f"{th}" if th is not None else llm.name
        out["answers"][label] = {k2: v for k2, v in a.items() if k2 != "details"}
        if th == cfg["llm"].get("min_coverage") or th is None:
            label = f"**{label} (défaut)**"
        lines.append(f"| {label} | {_pct(a['answer_accuracy'])} | {_pct(a['false_refusal_rate'])} | "
                     f"{_pct(a['grounded_but_wrong_rate'])} | {_pct(a['correct_refusal_rate'])} | "
                     f"{a['latency_ms_median']:.1f} ms |")
    # per-type accuracy needs the full answers: run the default pipeline once more
    per_type: dict[str, list[bool]] = defaultdict(list)
    lat = []
    failures = []
    for item in ds:
        t0 = time.perf_counter()
        ans = rag.ask(item["question"])
        lat.append(time.perf_counter() - t0)
        text = ans.answer + " " + " ".join(c.quote for c in ans.citations)
        ok = _answer_ok(item, ans.status, text)
        per_type[item["type"]].append(ok)
        if not ok:
            shown = ans.answer if ans.status == "grounded" else REFUSAL
            failures.append(f"- `{item['type']}` « {item['question']} » → {ans.status} : {shown[:140]}")
    lines += ["", "## Réponses par type de question (seuil par défaut)", "", "| Type | n | Correctes |",
              "|---|---|---|"]
    lines += [f"| {t} | {len(v)} | {_pct(sum(v) / len(v))} |" for t, v in sorted(per_type.items())]
    lines += ["", f"Latence médiane de bout en bout (recherche + réponse) : {1000 * statistics.median(lat):.1f} ms.",
              "", "## Échecs (seuil par défaut)", ""] + (failures or ["Aucun."])
    out["per_type"] = {t: sum(v) / len(v) for t, v in per_type.items()}
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_eval_v2(args, cfg) -> None:
    from .eval_v2 import main as eval_v2_main

    eval_v2_main(Path(args.dataset), Path(args.holdout) if args.holdout else None,
                 Path(args.out) if args.out else None)


def _smart(cfg):
    from .smart import FootballRAG

    return FootballRAG(build_pipeline(cfg))


def cmd_export(args, cfg) -> None:
    from .export import export_demo

    extra = tuple(p for p in (EVAL_PATH.parent / "qa_v2.jsonl", EVAL_PATH.parent / "qa_v2_holdout.jsonl")
                  if p.exists())
    size = export_demo(cfg, Path(args.out), Path(args.dataset), extra_datasets=extra)
    print(f"{args.out} écrit ({size / 1024:.0f} Ko)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="football-rag",
                                description="Questions-réponses sur des matchs de football, avec sources citées.")
    p.add_argument("-c", "--config", help="fichier YAML (mêmes clés que grounded-rag), ex. configs/llm.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="télécharger StatsBomb Open Data et régénérer le corpus + le jeu de test")
    b.add_argument("--raw", default=str(ROOT / "data" / "raw"), help="cache des JSON StatsBomb")
    b.add_argument("--out", default=str(CORPUS_DIR))
    b.add_argument("--eval-out", default=str(EVAL_PATH))
    b.add_argument("--download", action="store_true", help="forcer la vérification du téléchargement")
    a = sub.add_parser("ask", help="poser une question (ou mode interactif sans question)")
    a.add_argument("question", nargs="?")
    a.add_argument("--json", action="store_true")
    a.add_argument("--raw", action="store_true", help="moteur seul, sans l'analyseur football")
    s = sub.add_parser("search", help="afficher les passages trouvés et leur score")
    s.add_argument("question")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--raw", action="store_true", help="moteur seul, sans l'analyseur football")
    v = sub.add_parser("eval-v2", help="comparer moteur seul et analyseur football (jeu v2 + jeu réservé)")
    v.add_argument("--dataset", default=str(EVAL_PATH.parent / "qa_v2.jsonl"))
    v.add_argument("--holdout", default=str(EVAL_PATH.parent / "qa_v2_holdout.jsonl"))
    v.add_argument("--out", help="écrire le rapport Markdown ici (et un .json à côté)")
    e = sub.add_parser("eval", help="mesurer la recherche et les réponses sur le jeu de test")
    e.add_argument("--dataset", default=str(EVAL_PATH))
    e.add_argument("--compare", action="store_true", help="comparer bm25 / dense / hybrid")
    e.add_argument("--sweep", type=float, nargs="*", help="seuils d'abstention à comparer")
    e.add_argument("--out", help="écrire le rapport Markdown ici (et un .json à côté)")
    x = sub.add_parser("export-demo", help="exporter les passages pour la démo navigateur")
    x.add_argument("--out", default=str(ROOT / "demo" / "football-rag-data.js"))
    x.add_argument("--dataset", default=str(EVAL_PATH))
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    {"build": cmd_build, "ask": cmd_ask, "search": cmd_search, "eval": cmd_eval, "eval-v2": cmd_eval_v2,
     "export-demo": cmd_export}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
