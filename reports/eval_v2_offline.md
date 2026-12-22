# Évaluation v2 (hors ligne) : moteur seul vs analyseur football

Deux jeux de questions, mêmes corpus, index BM25 et réponse extractive (grounded-rag) :

1. **Jeu de développement** `data/eval/qa_v2.jsonl` : les 62 questions v1 + 84 nouvelles. L'analyseur a été mis au
   point en regardant les échecs de ce jeu : ses scores « après » sont optimistes.
2. **Jeu réservé** `data/eval/qa_v2_holdout.jsonl` : 59 questions tirées avec une autre graine (autres matchs,
   joueurs, équipes et surnoms) + 12 pièges hors corpus écrits avant toute mesure. Sept questions identiques à celles
   du jeu de développement ont été retirées après la première mesure (score avant retrait : 65 / 66). Limite : les
   gabarits de questions sont les mêmes que ceux du jeu de développement, donc il mesure la généralisation à d'autres
   entités et surnoms, pas à des formulations entièrement nouvelles.

Reproduire : `football-rag eval-v2 --out reports/eval_v2_offline.md`.

## 1. Jeu de développement

- Jeu de test : `qa_v2.jsonl` — 146 questions : 62 de la v1 (gabarits) + 84 nouvelles (paraphrases, argot, surnoms, sans accents, comparaisons, questions temporelles, déroulé du match, hors corpus).
- Corpus : 2332 passages. Même index BM25 et même réponse extractive (grounded-rag) dans les deux colonnes.
- **avant** : la question brute va au moteur. **après** : `football_rag.analyzer` + `football_rag.smart` (réécriture dans le vocabulaire du corpus, alias, filtres de métadonnées, type de document, comparaisons décomposées, détection du hors-corpus).
- Réponse correcte = réponse sourcée qui contient toutes les chaînes attendues (calculées depuis les données). Hors corpus : seul le refus est correct.

### Vue d'ensemble

| Sous-ensemble | n | Recall@1 | Recall@3 | Recall@5 | MRR | Réponses correctes | Refus corrects |
|---|---|---|---|---|---|---|---|
| v1 (gabarits) · avant | 62 | 58 % | 86 % | 100 % | 0.722 | 88 % | 100 % |
| v1 (gabarits) · après | 62 | 64 % | 100 % | 100 % | 0.777 | 100 % | 100 % |
| v2 (nouvelles questions) · avant | 84 | 39 % | 52 % | 67 % | 0.484 | 30 % | 83 % |
| v2 (nouvelles questions) · après | 84 | 68 % | 95 % | 98 % | 0.810 | 100 % | 100 % |
| Tout · avant | 146 | 47 % | 66 % | 81 % | 0.586 | 55 % | 90 % |
| Tout · après | 146 | 66 % | 97 % | 99 % | 0.796 | 100 % | 100 % |

### Par catégorie (avant → après)

| Catégorie | n | Recall@1 | Recall@5 | MRR | Réponses correctes / refus corrects |
|---|---|---|---|---|---|
| buteur | 7 | 0 % → 0 % | 100 % → 100 % | 0.31 → 0.33 | 100 % → **100 %** |
| buteur_paraphrase | 6 | 0 % → 0 % | 17 % → 100 % | 0.03 → 0.33 | 17 % → **100 %** |
| comparaison | 8 | 25 % → 25 % | 62 % → 100 % | 0.39 → 0.62 | 12 % → **100 %** |
| competition | 4 | 50 % → 50 % | 75 % → 100 % | 0.62 → 0.75 | 0 % → **100 %** |
| date | 5 | 100 % → 100 % | 100 % → 100 % | 1.00 → 1.00 | 100 % → **100 %** |
| deroule | 6 | 67 % → 83 % | 67 % → 100 % | 0.67 → 0.92 | 67 % → **100 %** |
| equipe | 5 | 100 % → 100 % | 100 % → 100 % | 1.00 → 1.00 | 100 % → **100 %** |
| equipe_paraphrase | 5 | 20 % → 60 % | 40 % → 80 % | 0.30 → 0.70 | 20 % → **100 %** |
| hors_corpus | 12 | — | — | — | refus 100 % → **100 %** |
| hors_corpus_v2 | 18 | — | — | — | refus 83 % → **100 %** |
| joueur | 7 | 100 % → 100 % | 100 % → 100 % | 1.00 → 1.00 | 100 % → **100 %** |
| joueur_argot | 8 | 25 % → 100 % | 100 % → 100 % | 0.44 → 1.00 | 0 % → **100 %** |
| joueur_xg | 4 | 100 % → 100 % | 100 % → 100 % | 1.00 → 1.00 | 100 % → **100 %** |
| paraphrase | 6 | 33 % → 83 % | 100 % → 100 % | 0.51 → 0.92 | 0 % → **100 %** |
| sans_accent | 6 | 100 % → 100 % | 100 % → 100 % | 1.00 → 1.00 | 100 % → **100 %** |
| score | 8 | 75 % → 75 % | 100 % → 100 % | 0.88 → 0.88 | 100 % → **100 %** |
| score_paraphrase | 8 | 50 % → 88 % | 75 % → 100 % | 0.62 → 0.92 | 12 % → **100 %** |
| temporel | 10 | 50 % → 90 % | 70 % → 100 % | 0.56 → 0.95 | 60 % → **100 %** |
| vainqueur | 2 | 0 % → 0 % | 100 % → 100 % | 0.50 → 0.50 | 100 % → **100 %** |
| xg | 6 | 0 % → 0 % | 100 % → 100 % | 0.31 → 0.33 | 100 % → **100 %** |
| xg_paraphrase | 5 | 0 % → 60 % | 40 % → 100 % | 0.12 → 0.73 | 0 % → **100 %** |

Latence médiane par question : 16.5 ms avant, 9.2 ms après.

### Échecs restants (après)

Aucun.

## 2. Jeu réservé (aucune question commune avec le jeu de développement)

- Jeu de test : `qa_v2_holdout.jsonl` — 71 questions : 0 de la v1 (gabarits) + 71 nouvelles (paraphrases, argot, surnoms, sans accents, comparaisons, questions temporelles, déroulé du match, hors corpus).
- Corpus : 2332 passages. Même index BM25 et même réponse extractive (grounded-rag) dans les deux colonnes.
- **avant** : la question brute va au moteur. **après** : `football_rag.analyzer` + `football_rag.smart` (réécriture dans le vocabulaire du corpus, alias, filtres de métadonnées, type de document, comparaisons décomposées, détection du hors-corpus).
- Réponse correcte = réponse sourcée qui contient toutes les chaînes attendues (calculées depuis les données). Hors corpus : seul le refus est correct.

### Vue d'ensemble

| Sous-ensemble | n | Recall@1 | Recall@3 | Recall@5 | MRR | Réponses correctes | Refus corrects |
|---|---|---|---|---|---|---|---|
| v2 (nouvelles questions) · avant | 71 | 41 % | 58 % | 71 % | 0.510 | 29 % | 83 % |
| v2 (nouvelles questions) · après | 71 | 73 % | 98 % | 98 % | 0.842 | 98 % | 100 % |

### Par catégorie (avant → après)

| Catégorie | n | Recall@1 | Recall@5 | MRR | Réponses correctes / refus corrects |
|---|---|---|---|---|---|
| buteur_paraphrase | 6 | 0 % → 17 % | 17 % → 83 % | 0.03 → 0.42 | 0 % → **83 %** |
| comparaison | 8 | 25 % → 25 % | 50 % → 100 % | 0.35 → 0.62 | 25 % → **100 %** |
| deroule | 6 | 67 % → 83 % | 100 % → 100 % | 0.75 → 0.92 | 67 % → **100 %** |
| equipe_paraphrase | 5 | 40 % → 80 % | 60 % → 100 % | 0.47 → 0.90 | 20 % → **100 %** |
| hors_corpus_v2 | 12 | — | — | — | refus 83 % → **100 %** |
| joueur_argot | 8 | 25 % → 100 % | 88 % → 100 % | 0.42 → 1.00 | 0 % → **100 %** |
| sans_accent | 6 | 100 % → 100 % | 100 % → 100 % | 1.00 → 1.00 | 100 % → **100 %** |
| score_paraphrase | 8 | 50 % → 100 % | 75 % → 100 % | 0.62 → 1.00 | 0 % → **100 %** |
| temporel | 7 | 57 % → 86 % | 86 % → 100 % | 0.67 → 0.93 | 57 % → **100 %** |
| xg_paraphrase | 5 | 0 % → 60 % | 60 % → 100 % | 0.23 → 0.73 | 0 % → **100 %** |

Latence médiane par question : 14.4 ms avant, 9.3 ms après.

### Échecs restants (après)

- `buteur_paraphrase` ho013 → grounded : Aucun but n'a été marqué pendant le match Maroc - Croatie. Le premier but du match Croatie - Maroc a été marqué par Joško Gvardiol (Croatie) à la 7e m
