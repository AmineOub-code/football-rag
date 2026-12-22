"""Evaluation v2: the grounded-rag engine alone ("avant") vs the same engine behind the football analyzer ("après").

Both variants share the same corpus, index (BM25) and extractive answerer; "après" adds query rewriting, alias
resolution, metadata filters, document-type preference, comparison decomposition and out-of-scope detection
(football_rag.analyzer + football_rag.smart). Metrics per question category:

- Recall@1 / Recall@3 / Recall@5 and MRR: rank of the expected passage (document + section). For a comparison the
  question counts as found at the rank where *all* expected passages have been retrieved.
- Réponses correctes: the answer is grounded and contains every expected string (computed from the data).
- Refus corrects: for out-of-scope questions, the only correct behaviour is to refuse.
"""
from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from grounded_rag.evaluation import load_dataset

from .analyzer import fold
from .pipeline import build_pipeline, load_config
from .smart import FootballRAG

K = 5


def _rank(hits, item) -> int | None:
    targets = item.get("targets") or [{"doc": item["doc"], "section": item["section"]}]
    ranks = []
    for t in targets:
        r = next((n for n, h in enumerate(hits, 1)
                  if h.chunk.doc == t["doc"] and fold(t["section"]) in fold(h.chunk.section)), None)
        if r is None:
            return None
        ranks.append(r)
    return max(ranks)


def _correct(item, ans) -> bool:
    if not item["answerable"]:
        return ans.status != "grounded"
    text = fold(ans.answer + " " + " ".join(c.quote for c in ans.citations))
    alts = [[k] if isinstance(k, str) else k for k in item["keywords"]]  # a keyword may list alternatives
    return ans.status == "grounded" and all(any(fold(x) in text for x in alt) for alt in alts)


def run(dataset: list[dict], retrieve, ask) -> dict:
    rows = []
    for item in dataset:
        t0 = time.perf_counter()
        hits = retrieve(item["question"]) if item["answerable"] else []
        ans = ask(item["question"])
        rows.append({"id": item["id"], "category": item["category"], "version": item.get("version", 1),
                     "answerable": item["answerable"], "rank": _rank(hits, item) if item["answerable"] else None,
                     "status": ans.status, "correct": _correct(item, ans), "answer": ans.answer[:200],
                     "ms": 1000 * (time.perf_counter() - t0)})
    return {"rows": rows}


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    oos = [r for r in rows if not r["answerable"]]
    out = {"n": len(rows), "n_answerable": len(ans), "n_out_of_scope": len(oos)}
    if ans:
        ranks = [r["rank"] for r in ans]
        out.update({
            "recall@1": sum(x is not None and x <= 1 for x in ranks) / len(ans),
            "recall@3": sum(x is not None and x <= 3 for x in ranks) / len(ans),
            f"recall@{K}": sum(x is not None and x <= K for x in ranks) / len(ans),
            "mrr": sum(1 / x for x in ranks if x) / len(ans),
            "answer_accuracy": sum(r["correct"] for r in ans) / len(ans),
            "false_refusal": sum(r["status"] != "grounded" for r in ans) / len(ans),
        })
    if oos:
        out["correct_refusal"] = sum(r["correct"] for r in oos) / len(oos)
    out["latency_ms_median"] = statistics.median(r["ms"] for r in rows) if rows else 0.0
    return out


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f} %"


def evaluate(dataset_path: Path, config: dict | None = None) -> dict:
    ds = load_dataset(dataset_path)
    rag = build_pipeline(config or load_config())
    smart = FootballRAG(rag)
    results = {
        "avant": run(ds, lambda q: rag.retrieve(q, K), rag.ask),
        "après": run(ds, lambda q: smart.retrieve(q, K), smart.ask),
    }
    report: dict = {"corpus_passages": len(rag.chunks), "dataset": str(dataset_path.name), "variants": {}}
    for name, res in results.items():
        rows = res["rows"]
        cats = defaultdict(list)
        for r in rows:
            cats[r["category"]].append(r)
        report["variants"][name] = {
            "all": summarize(rows),
            "v1": summarize([r for r in rows if r["version"] == 1]),
            "v2": summarize([r for r in rows if r["version"] == 2]),
            "by_category": {c: summarize(v) for c, v in sorted(cats.items())},
            "failures": [r for r in rows if not r["correct"]],
        }
    return report


def to_markdown(report: dict, title: str = "# Évaluation v2 (hors ligne) : moteur seul vs analyseur football") -> str:
    b, a = report["variants"]["avant"], report["variants"]["après"]
    lines = [
        title, "",
        f"- Jeu de test : `{report['dataset']}` — {b['all']['n']} questions : {b['v1']['n']} de la v1 "
        f"(gabarits) + {b['v2']['n']} nouvelles (paraphrases, argot, surnoms, sans accents, comparaisons, "
        f"questions temporelles, déroulé du match, hors corpus).",
        f"- Corpus : {report['corpus_passages']} passages. Même index BM25 et même réponse extractive "
        "(grounded-rag) dans les deux colonnes.",
        "- **avant** : la question brute va au moteur. **après** : `football_rag.analyzer` + `football_rag.smart` "
        "(réécriture dans le vocabulaire du corpus, alias, filtres de métadonnées, type de document, comparaisons "
        "décomposées, détection du hors-corpus).",
        "- Réponse correcte = réponse sourcée qui contient toutes les chaînes attendues (calculées depuis les "
        "données). Hors corpus : seul le refus est correct.", "",
        "## Vue d'ensemble", "",
        "| Sous-ensemble | n | Recall@1 | Recall@3 | Recall@5 | MRR | Réponses correctes | Refus corrects |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("v1", "v1 (gabarits)"), ("v2", "v2 (nouvelles questions)"), ("all", "Tout")):
        if not b[key]["n"] or (key == "all" and not (b["v1"]["n"] and b["v2"]["n"])):
            continue
        for name, v in (("avant", b), ("après", a)):
            s = v[key]
            lines.append(f"| {label} · {name} | {s['n']} | {_pct(s.get('recall@1'))} | {_pct(s.get('recall@3'))} | "
                         f"{_pct(s.get('recall@5'))} | {s.get('mrr', 0):.3f} | {_pct(s.get('answer_accuracy'))} | "
                         f"{_pct(s.get('correct_refusal'))} |")
    lines += ["", "## Par catégorie (avant → après)", "",
              "| Catégorie | n | Recall@1 | Recall@5 | MRR | Réponses correctes / refus corrects |",
              "|---|---|---|---|---|---|"]
    for cat in sorted(b["by_category"]):
        x, y = b["by_category"][cat], a["by_category"][cat]
        if x["n_answerable"]:
            lines.append(f"| {cat} | {x['n']} | {_pct(x['recall@1'])} → {_pct(y['recall@1'])} | "
                         f"{_pct(x['recall@5'])} → {_pct(y['recall@5'])} | {x['mrr']:.2f} → {y['mrr']:.2f} | "
                         f"{_pct(x['answer_accuracy'])} → **{_pct(y['answer_accuracy'])}** |")
        else:
            lines.append(f"| {cat} | {x['n']} | — | — | — | refus {_pct(x['correct_refusal'])} → "
                         f"**{_pct(y['correct_refusal'])}** |")
    lines += ["", f"Latence médiane par question : {b['all']['latency_ms_median']:.1f} ms avant, "
                  f"{a['all']['latency_ms_median']:.1f} ms après.", "",
              "## Échecs restants (après)", ""]
    fails = a["failures"]
    lines += [f"- `{r['category']}` {r['id']} → {r['status']} : {r['answer'][:150]}" for r in fails] or ["Aucun."]
    return "\n".join(lines) + "\n"


INTRO = """# Évaluation v2 (hors ligne) : moteur seul vs analyseur football

Deux jeux de questions, mêmes corpus, index BM25 et réponse extractive (grounded-rag) :

1. **Jeu de développement** `data/eval/qa_v2.jsonl` : les 62 questions v1 + 84 nouvelles. L'analyseur a été mis au
   point en regardant les échecs de ce jeu : ses scores « après » sont optimistes.
2. **Jeu réservé** `data/eval/qa_v2_holdout.jsonl` : 59 questions tirées avec une autre graine (autres matchs,
   joueurs, équipes et surnoms) + 12 pièges hors corpus écrits avant toute mesure. Sept questions identiques à celles
   du jeu de développement ont été retirées après la première mesure (score avant retrait : 65 / 66). Limite : les
   gabarits de questions sont les mêmes que ceux du jeu de développement, donc il mesure la généralisation à d'autres
   entités et surnoms, pas à des formulations entièrement nouvelles.

Reproduire : `football-rag eval-v2 --out reports/eval_v2_offline.md`.
"""


def main(dataset: Path, holdout: Path | None, out: Path | None) -> dict:
    dev = evaluate(dataset)
    parts = [INTRO, to_markdown(dev, "## 1. Jeu de développement").replace("\n## ", "\n### ")]
    reports = {"dev": dev}
    if holdout and holdout.exists():
        ho = evaluate(holdout)
        reports["holdout"] = ho
        parts.append(to_markdown(ho, "## 2. Jeu réservé (aucune question commune avec le jeu de développement)")
                     .replace("\n## ", "\n### "))
    md = "\n".join(parts)
    print(md)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")
    return reports
