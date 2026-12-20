# Football RAG

[![CI](https://github.com/AmineOub-code/football-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AmineOub-code/football-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Démo](https://img.shields.io/badge/d%C3%A9mo-dans%20le%20navigateur-1F4E8C)
![Licence](https://img.shields.io/badge/licence-MIT-green)

**Des questions en français sur 173 matchs de football, des réponses qui citent leur source, ou un refus quand le
corpus ne contient pas la réponse.**

Couverture : les matchs du PSG en Ligue 1 2021/22 et 2022/23, la Coupe du monde 2022 et l'Euro 2024
([StatsBomb Open Data](https://github.com/statsbomb/open-data)). Le corpus de 302 documents est **généré à partir
des données d'événements** (buts, tirs, xG, cartons, compositions) : aucune phrase n'est écrite à la main ni par un
LLM.

```text
$ football-rag ask "Combien de buts Kylian Mbappé a-t-il marqués en Coupe du monde 2022 ?"

✔ [grounded] Kylian Mbappé a marqué 8 buts en Coupe du monde 2022, dont 2 sur penalty (hors tirs au but). ...

  [1] joueur-kylian-mbappe-coupe-du-monde-2022.md · Kylian Mbappé · Coupe du monde 2022 > Buts marqués par Kylian Mbappé en Coupe du monde 2022
      « Kylian Mbappé a marqué 8 buts en Coupe du monde 2022, dont 2 sur penalty (hors tirs au but). »

$ football-rag ask "Combien de spectateurs ont assisté à la finale de la Coupe du monde 2022 ?"

∅ [refused] Je ne trouve pas la réponse dans le corpus : je préfère ne rien affirmer plutôt qu'inventer.
```

Le moteur est mon projet [grounded-rag](https://github.com/AmineOub-code/grounded-rag), réutilisé tel quel comme
dépendance : ce dépôt apporte le corpus, le jeu d'évaluation, la configuration et une démo qui tourne entièrement
dans le navigateur.

## Démo dans le navigateur

`demo/index.html` (ouvrir le fichier, aucun serveur nécessaire) : la même recherche BM25 et la même réponse
extractive, **portées en JavaScript sans dépendance**, sur les 1 561 passages du corpus. Indexation en ~50 ms,
réponse en quelques millisecondes, aucune requête réseau : la page fonctionne sous une Content-Security-Policy
stricte (`script-src 'self'`, `connect-src 'none'`). Chaque citation s'ouvre sur son passage, mots de la question
surlignés, et un panneau « Pourquoi ? » montre les passages trouvés, leur score BM25 et la part de la question
couverte. La même démo est intégrée à mon portfolio.

Le portage est vérifié par des tests (`node --test tests/js/engine.test.cjs`) contre le pipeline Python sur les 62
questions d'évaluation : **mêmes réponses et mêmes refus dans 100 % des cas**, même premier passage dans 100 % des
cas en comptant les égalités de score exactes (90,3 % sans les compter : `numpy.argsort` n'est pas stable et
départage les ex æquo dans un ordre arbitraire).

## Architecture

```mermaid
flowchart LR
    SB[(StatsBomb<br/>Open Data<br/>173 matchs)] -->|build_corpus| D[302 documents Markdown<br/>match · équipe · joueur · compétition]
    SB -->|mêmes faits| E[Jeu d'évaluation<br/>62 questions]
    D --> C[Découpage par section<br/>titre conservé dans chaque passage]
    C --> B[BM25<br/>grounded-rag]
    Q[Question] --> B
    B -->|top 5 passages| X[Réponse extractive<br/>phrases copiées + citations]
    X -->|couverture ≥ seuil| OK[✔ Réponse sourcée]
    X -->|sinon| NO[∅ Refus]
    C -->|export| JS[Démo navigateur<br/>même logique en JS]
```

Choix de conception :

| Choix | Pourquoi |
|---|---|
| Corpus généré depuis les événements | Chaque phrase est un fait calculé (score, buteur, minute, xG, cartons) : rien à vérifier à la main, et le jeu de test peut être généré à partir des mêmes faits. |
| Un fait par section, équipes et date dans le titre | Le titre fait partie du contexte de chaque phrase pour la réponse extractive. Avec plusieurs faits par section, les phrases étaient à égalité et la plus courte l'emportait. Restructurer le corpus ainsi, et préciser la date dans les questions de Ligue 1, a fait passer les réponses correctes de 56 % à 88 %. |
| Date dans le titre des matchs de Ligue 1 | Le PSG rencontre chaque adversaire deux fois par saison : sans la date, « PSG - Nice » est ambigu. |
| BM25 par défaut | Meilleur rappel mesuré sur ce corpus (noms propres, scores, années) et facile à porter à l'identique en JavaScript. |
| Réponse extractive, seuil d'abstention 0,5 | Elle ne peut pas inventer : elle copie des phrases. Les mots de la question absents du corpus (« salaire », « spectateurs ») pèsent le plus lourd et font refuser. |

## Démarrage rapide (hors ligne, sans GPU)

```bash
git clone https://github.com/AmineOub-code/football-rag && cd football-rag
pip install -e ".[dev]"          # installe aussi grounded-rag depuis GitHub
football-rag ask "Qui a remporté l'Euro 2024 ?"
football-rag ask                 # mode interactif
football-rag search "Quel est le bilan de Maroc en Coupe du monde 2022 ?"
football-rag eval --compare --sweep 0.4 0.5 0.6 0.7 --out reports/my_eval.md
pytest -q && node --test tests/js/engine.test.cjs
```

Le corpus est versionné dans `data/corpus/` : tout fonctionne juste après le clone. Pour le régénérer à partir des
données brutes (téléchargement d'environ 540 Mo depuis GitHub, mis en cache dans `data/raw/`) :

```bash
football-rag build          # corpus + jeu d'évaluation
football-rag export-demo    # demo/football-rag-data.js + résultats de référence pour les tests JS
```

Avec un LLM local (toute API compatible OpenAI : Ollama, vLLM…), grounded-rag vérifie que chaque citation se
trouve bien dans son passage, chiffres compris, puis s'abstient sinon :

```bash
football-rag -c configs/llm.yaml ask "Qui a marqué en finale de la Coupe du monde 2022 ?"
```

## Résultats

Jeu d'évaluation généré automatiquement à partir des données (`data/eval/qa.jsonl`) : 50 questions avec réponse
(score, buteur, xG, date, buts et xG d'un joueur, bilan d'une équipe, vainqueur, plus 6 paraphrases) et **12
questions hors corpus** (salaire, transfert, Ballon d'or, Coupe du monde 2018, spectateurs…). Mesuré avec la
configuration par défaut (`reports/eval_offline.md`, reproductible avec la commande `eval` ci-dessus) :

| Recherche | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| **BM25 (défaut)** | 66,0 % | **100 %** | **100 %** | **0,820** |
| Embeddings (n-grammes de caractères) | 56,0 % | 82,0 % | 90,0 % | 0,698 |
| Hybride (RRF) | 68,0 % | 94,0 % | 98,0 % | 0,791 |

| Seuil d'abstention | Réponses correctes | Refus à tort | Réponse fausse | Refus corrects (hors corpus) |
|---|---|---|---|---|
| 0,4 | 88,0 % | 4,0 % | 8,0 % | 58,3 % |
| **0,5 (défaut)** | **88,0 %** | 6,0 % | 6,0 % | **100 %** |
| 0,6 | 84,0 % | 10,0 % | 6,0 % | 100 % |
| 0,7 | 72,0 % | 28,0 % | 0,0 % | 100 % |

Par type de question, au seuil 0,5 : **100 %** sur les 44 questions formulées comme le corpus (score, buteur, xG,
date, joueur, équipe, vainqueur) et sur les 12 questions hors corpus, **0 %** sur les 6 paraphrases. Latence
médiane : environ 5 ms par question en Python sur un processeur de serveur, quelques millisecondes dans le
navigateur.

### Ce que disent ces chiffres, sans les embellir

- **Les questions « modèles » réussissent parce qu'elles reprennent le vocabulaire du corpus.** Le corpus et les
  modèles de questions ont été écrits ensemble, et le seuil de 0,5 a été choisi sur ce même jeu. Les 88 % sont donc
  une borne haute pour des questions bien formulées, pas une mesure sur de vrais utilisateurs.
- **Les paraphrases échouent toutes.** « Comment s'est terminée la rencontre… » est refusée (le corpus dit
  « score final ») : c'est l'échec acceptable. « Combien de réalisations… » répond à côté (passes décisives et xG au
  lieu des buts) : c'est l'échec dangereux, et c'est exactement là qu'un LLM avec vérification des citations
  (`configs/llm.yaml`) ou des embeddings denses doivent prendre le relais.
- **Le refus fonctionne bien hors corpus** (12/12) grâce au poids des mots inconnus du corpus. Le seuil 0,4 laisse
  passer 5 questions hors corpus sur 12 : la valeur 0,5 est un réglage de sécurité.

## Limites connues

- **Recherche lexicale** : l'ordre des mots est ignoré. « Qui a marqué pour l'Argentine en finale ? » peut renvoyer
  aussi un but de la France, car les deux équipes sont dans le titre du passage et la réponse garde les deux phrases
  les mieux couvertes.
- **Minutes** : la minute affichée est l'horloge StatsBomb + 1. Un but à 90+3 apparaît comme « 94e minute ».
- **Ligue 1** : les données ouvertes ne contiennent que les matchs du PSG ; les classements ne sont pas calculables.
- **Passes décisives** : ce sont celles de StatsBomb (`goal_assist`), qui peuvent différer des statistiques
  officielles.

## Structure

```text
football_rag/
  corpus.py     StatsBomb JSON -> documents Markdown (match, équipe, joueur, compétition) + manifeste des faits
  evalset.py    jeu d'évaluation généré à partir des faits (questions modèles, paraphrases, hors corpus)
  pipeline.py   configuration football du moteur grounded-rag (BM25 + réponse extractive)
  export.py     export des passages pour la démo + résultats de référence pour les tests JS
  cli.py        football-rag build | ask | search | eval | export-demo
demo/           démo navigateur : index.html, football-rag.js (moteur + interface), données, styles
data/corpus/    302 documents générés · data/eval/qa.jsonl : 62 questions
tests/          pytest (corpus, pipeline, CLI, export) + tests/js (portage JS contre Python)
reports/        rapport d'évaluation hors ligne
```

## Données et licence

Code sous licence MIT. Données : **StatsBomb Open Data** (https://github.com/statsbomb/open-data), utilisées
conformément à leur licence, qui impose de citer StatsBomb comme source ; chaque document du corpus le rappelle.

## Auteur

Amine Oubraim · [LinkedIn](https://www.linkedin.com/in/amine-o-11769a202/) · projets liés :
[grounded-rag](https://github.com/AmineOub-code/grounded-rag) (le moteur RAG),
[football-analyst-agent](https://github.com/AmineOub-code/football-analyst-agent) (agent LLM sur les mêmes données),
[football-analytics-yolo](https://github.com/AmineOub-code/football-analytics-yolo) (vision par ordinateur).
