# Rapport d'évaluation (hors ligne)

- Corpus : 302 documents, 1561 passages · jeu de test : `qa.jsonl` (50 questions avec réponse, 12 hors corpus)
- Recherche par défaut : `bm25` · réponse : `extractive-baseline` (seuil d'abstention 0.5) · top_k = 5
- Machine : x86_64, Python 3.13.18

## Recherche

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 66.0 % | 100.0 % | 100.0 % | 0.820 |
| dense | 56.0 % | 82.0 % | 90.0 % | 0.698 |
| hybrid | 68.0 % | 94.0 % | 98.0 % | 0.791 |

## Réponses

| Seuil | Réponses correctes | Refus à tort | Réponse fausse | Refus corrects (hors corpus) | Latence médiane |
|---|---|---|---|---|---|
| 0.4 | 88.0 % | 4.0 % | 8.0 % | 58.3 % | 12.4 ms |
| **0.5 (défaut)** | 88.0 % | 6.0 % | 6.0 % | 100.0 % | 13.7 ms |
| 0.6 | 84.0 % | 10.0 % | 6.0 % | 100.0 % | 13.0 ms |
| 0.7 | 72.0 % | 28.0 % | 0.0 % | 100.0 % | 13.5 ms |

## Réponses par type de question (seuil par défaut)

| Type | n | Correctes |
|---|---|---|
| buteur | 7 | 100.0 % |
| date | 5 | 100.0 % |
| equipe | 5 | 100.0 % |
| hors_corpus | 12 | 100.0 % |
| joueur | 7 | 100.0 % |
| joueur_xg | 4 | 100.0 % |
| paraphrase | 6 | 0.0 % |
| score | 8 | 100.0 % |
| vainqueur | 2 | 100.0 % |
| xg | 6 | 100.0 % |

Latence médiane de bout en bout (recherche + réponse) : 13.3 ms.

## Échecs (seuil par défaut)

- `paraphrase` « Comment s'est terminée la rencontre entre Paris Saint-Germain et Stade de Reims (Ligue 1 2021/2022) ? » → refused : Je ne trouve pas la réponse dans le corpus : je préfère ne rien affirmer plutôt qu'inventer.
- `paraphrase` « Comment s'est terminée la rencontre entre Paris Saint-Germain et Lorient (Ligue 1 2022/2023) ? » → refused : Je ne trouve pas la réponse dans le corpus : je préfère ne rien affirmer plutôt qu'inventer.
- `paraphrase` « Comment s'est terminée la rencontre entre Slovénie et Serbie (Euro 2024) ? » → refused : Je ne trouve pas la réponse dans le corpus : je préfère ne rien affirmer plutôt qu'inventer.
- `paraphrase` « Hugo Ekitike : combien de réalisations en Ligue 1 2022/2023 ? » → grounded : Hugo Ekitike a délivré 4 passes décisives en Ligue 1 2022/2023. Hugo Ekitike totalise 2,44 xG en Ligue 1 2022/2023, pour 19 tirs.
- `paraphrase` « Vincent Aboubakar : combien de réalisations en Coupe du monde 2022 ? » → grounded : Vincent Aboubakar a délivré 1 passe décisive en Coupe du monde 2022. Vincent Aboubakar totalise 0,53 xG en Coupe du monde 2022, pour 6 tirs.
- `paraphrase` « Lionel Messi : combien de réalisations en Ligue 1 2022/2023 ? » → grounded : Lionel Messi a délivré 14 passes décisives en Ligue 1 2022/2023. Lionel Messi totalise 13,87 xG en Ligue 1 2022/2023, pour 129 tirs.
