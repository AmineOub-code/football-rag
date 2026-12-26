# Football RAG

[![CI](https://github.com/AmineOub-code/football-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AmineOub-code/football-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Démo](https://img.shields.io/badge/d%C3%A9mo-dans%20le%20navigateur-1F4E8C)
![Licence](https://img.shields.io/badge/licence-MIT-green)

**Des questions en français sur 173 matchs de football, des réponses qui citent leur source, ou un refus quand le
corpus ne contient pas la réponse.**

| Mesuré sans LLM, analyseur activé | Justes | Fausses | Refus à tort |
|---|---|---|---|
| 59 questions neuves, tournures prévues (autres joueurs, équipes et matchs qu'au réglage) | **58** | 0 | 1 |
| 30 questions libres, écrites par un lecteur qui ne connaissait pas les règles | **22** | 2 | 6 |

Le deuxième chiffre est celui qu'un visiteur rencontre. [Détail et limites](#questions-libres).

**[Essayer dans le navigateur](https://ao-qbykf8letw.vercel.app/#p-rag)**

Couverture : les matchs du PSG en Ligue 1 2021/22 et 2022/23, la Coupe du monde 2022 et l'Euro 2024
([StatsBomb Open Data](https://github.com/statsbomb/open-data)). Le corpus de 302 documents est **généré à partir
des données d'événements** (buts, tirs, xG, cartons, remplacements, compositions) : aucune phrase n'est écrite à la
main ni par un LLM. Chaque document porte des **métadonnées** (compétition, saison, date, phase, équipes, joueurs,
alias) et un **analyseur de questions football** comprend la façon dont on parle vraiment de foot :
« Mbappé, combien de pions au Mondial ? », « PSG - OM le 17 avril 2022, ça a donné quoi ? », « Qui a marqué le plus
entre Mbappé et Messi ? ».

```text
$ football-rag ask "Combien de pions a planté Mbappé au Mondial ?"
Question réécrite : Combien de buts a marqué Kylian Mbappé au Coupe du monde 2022 ?
Filtres : {'competitions': ['Coupe du monde 2022'], 'players': ['Kylian Mbappé'], 'doc_type': 'player'}

✔ [grounded] Kylian Mbappé a marqué 8 buts en Coupe du monde 2022, dont 2 sur penalty (hors tirs au but). ...

  [1] joueur-kylian-mbappe-coupe-du-monde-2022.md · Kylian Mbappé · Coupe du monde 2022 > Buts marqués par Kylian Mbappé en Coupe du monde 2022
      « Kylian Mbappé a marqué 8 buts en Coupe du monde 2022, dont 2 sur penalty (hors tirs au but). »

$ football-rag ask "Combien de buts Mbappé a-t-il marqués en Ligue 1 2023/2024 ?"

∅ [refused] Hors du corpus : saison 2023/2024.
```

Le moteur est mon projet [grounded-rag](https://github.com/AmineOub-code/grounded-rag), réutilisé tel quel comme
dépendance : ce dépôt apporte le corpus et ses métadonnées, la couche métier football (analyseur, filtres,
comparaisons), les jeux d'évaluation et une démo qui tourne entièrement dans le navigateur.

## Démo dans le navigateur

`demo/index.html` (ouvrir le fichier, aucun serveur nécessaire) : l'analyseur football, la recherche BM25 et la
réponse extractive, **portés en JavaScript sans dépendance**, sur 2 159 passages (les compositions d'équipe sont
laissées de côté pour alléger la page). Indexation en ~50 ms, réponse en quelques millisecondes, aucune requête
réseau : la page fonctionne sous une Content-Security-Policy stricte (`script-src 'self'`, `connect-src 'none'`).
La démo affiche la question telle qu'elle a été comprise (réécriture, filtres, comparaison), chaque citation
s'ouvre sur son passage, et une case permet de couper l'analyseur pour comparer avec le moteur seul. Fichier de
données : 495 Kio (147 Kio compressé), grâce à un dictionnaire de phrases fréquentes décodé au chargement. La même
démo est intégrée à mon portfolio.

Le portage est vérifié par des tests (`node --test tests/js/engine.test.cjs`) contre Python sur 217 questions
(v1, v2 et jeu réservé) : **analyse identique (réécriture, filtres, comparaison) dans 100 % des cas**, même premier
passage, même statut et même réponse dans 100 % des cas avec l'analyseur. Pour le moteur seul, mêmes statuts et
mêmes réponses dans 100 % des cas, même premier passage dans 100 % des cas en comptant les égalités de score exactes
(`numpy.argsort` n'est pas stable et départage les ex æquo dans un ordre arbitraire).

## Architecture

```mermaid
flowchart LR
    SB[(StatsBomb<br/>Open Data<br/>173 matchs)] -->|build_corpus| D[302 documents Markdown<br/>+ métadonnées YAML]
    SB -->|lexique| L[Alias joueurs, équipes,<br/>compétitions]
    SB -->|mêmes faits| E[Jeux d'évaluation<br/>v1 · v2 · réservé]
    D --> C[Découpage par section<br/>métadonnées sur chaque passage]
    Q[Question] --> A[Analyseur football<br/>alias · argot · dates · phases<br/>hors corpus · comparaisons]
    L --> A
    A -->|hors corpus| NO[∅ Refus]
    A -->|réécriture + filtres| B[BM25 grounded-rag<br/>filtré par métadonnées]
    C --> B
    B -->|top 5 passages| X[Réponse extractive<br/>phrases copiées + citations]
    X -->|couverture ≥ seuil| OK[✔ Réponse sourcée]
    X -->|sinon| NO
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
| Analyseur à règles plutôt qu'un modèle | Le domaine est fermé et connu : 4 compétitions, ~70 équipes, ~1 000 joueurs. Des alias et des règles explicites suffisent, s'expliquent dans l'interface, tournent en quelques millisecondes et se portent à l'identique en JavaScript. |
| Métadonnées en front matter | Filtres durs : une question sur la saison 2023/2024 ne peut pas recevoir la réponse de 2022/2023, une question datée ne lit que le match de ce jour-là. |
| Comparaisons décomposées | « Qui a marqué le plus entre Mbappé et Messi ? » devient une sous-question par joueur : la réponse cite un fait sourcé par joueur au lieu de mélanger les passages. |

## Démarrage rapide (hors ligne, sans GPU)

```bash
git clone https://github.com/AmineOub-code/football-rag && cd football-rag
pip install -e ".[dev]"          # installe aussi grounded-rag depuis GitHub
football-rag ask "Qui a remporté l'Euro 2024 ?"
football-rag ask "Les Bleus ont gagné combien de matchs à l'Euro ?"
football-rag ask --raw "Les Bleus ont gagné combien de matchs à l'Euro ?"   # moteur seul, pour comparer
football-rag ask                 # mode interactif
football-rag search "Quel est le bilan de Maroc en Coupe du monde 2022 ?"
football-rag eval --compare --sweep 0.4 0.5 0.6 0.7 --out reports/my_eval.md
football-rag eval-v2 --out reports/my_eval_v2.md   # moteur seul vs analyseur, jeu v2 + jeu réservé
pytest -q && node --test tests/js/engine.test.cjs
```

Le corpus est versionné dans `data/corpus/` : tout fonctionne juste après le clone. Pour le régénérer à partir des
données brutes (téléchargement d'environ 540 Mo depuis GitHub, mis en cache dans `data/raw/`) :

```bash
football-rag build          # corpus + lexique d'alias + jeux d'évaluation v1, v2 et réservé
football-rag export-demo    # demo/football-rag-data.js + résultats de référence pour les tests JS
```

Avec un LLM local (toute API compatible OpenAI : Ollama, vLLM…), grounded-rag vérifie que chaque citation se
trouve bien dans son passage, chiffres compris, puis s'abstient sinon :

```bash
football-rag -c configs/llm.yaml ask "Qui a marqué en finale de la Coupe du monde 2022 ?"
```

## Résultats

Trois jeux de questions, tous générés à partir des données (chaque réponse attendue est vérifiée dans le texte du
document attendu) :

- **v1** (`data/eval/qa.jsonl`, 62 questions) : questions « modèles » formulées comme le corpus, 6 paraphrases et
  12 questions hors corpus.
- **v2** (`data/eval/qa_v2.jsonl`, v1 + 84 nouvelles) : surnoms (« PSG », « l'OM », « les Bleus »), nom de famille
  seul, argot (« pions », « planté »), « Mondial » / « Euro » / « L1 21/22 », sans accents, comparaisons, questions
  temporelles (date, minute d'un but, score à la pause), remplacements et expulsions, et 18 pièges hors corpus
  (Ligue des champions, Mondial 2018, Ligue 1 2023/2024, Benzema au Mondial 2022, Lens - Lille…).
- **jeu réservé** (`data/eval/qa_v2_holdout.jsonl`, 71 questions) : mêmes gabarits que la v2 mais autres matchs,
  joueurs, équipes et surnoms (autre graine), plus 12 pièges écrits avant toute mesure. Aucune question commune avec
  les jeux v1 et v2 : sept doublons, présents dans une première version, ont été retirés (un test le garantit).

### Moteur seul vs analyseur football (`reports/eval_v2_offline.md`)

Même corpus, même index BM25, même réponse extractive dans les deux colonnes ; seule la couche métier change.

| Jeu | Réponses correctes (avant → après) | Refus corrects hors corpus | Recall@3 | MRR |
|---|---|---|---|---|
| v1 (62) | 88 % → **100 %** | 100 % → 100 % | 86 % → 100 % | 0,72 → 0,78 |
| v2, nouvelles questions (84) | 30 % → **100 %** | 83 % → 100 % | 52 % → 95 % | 0,48 → 0,81 |
| **Jeu réservé (71)** | **29 % (17/59) → 98 % (58/59)** | **83 % (10/12) → 100 % (12/12)** | 58 % → 98 % | 0,51 → 0,84 |

Sur le jeu réservé, par catégorie (réponses correctes, avant → après) : argot et nom seul 0 % → 100 %, scores avec
surnoms 0 % → 100 %, buteurs 0 % → 83 %, xG reformulés 0 % → 100 %, bilans d'équipe 20 % → 100 %, comparaisons
25 % → 100 %, questions temporelles 57 % → 100 %, remplacements et expulsions 67 % → 100 %.

### Moteur seul sur la v1 (`reports/eval_offline.md`)

| Recherche | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| **BM25 (défaut)** | 58,0 % | 86,0 % | **100 %** | **0,722** |
| Embeddings (n-grammes de caractères) | 20,0 % | 48,0 % | 80,0 % | 0,405 |
| Hybride (RRF) | 34,0 % | 68,0 % | 94,0 % | 0,561 |

| Seuil d'abstention | Réponses correctes | Refus à tort | Réponse fausse | Refus corrects (hors corpus) |
|---|---|---|---|---|
| 0,4 | 88,0 % | 4,0 % | 8,0 % | 83,3 % |
| **0,5 (défaut)** | **88,0 %** | 6,0 % | 6,0 % | **100 %** |
| 0,6 | 84,0 % | 10,0 % | 6,0 % | 100 % |
| 0,7 | 70,0 % | 28,0 % | 2,0 % | 100 % |

Le corpus enrichi (récit, déroulé minute par minute, xG par mi-temps) a fait passer le Recall@1 du moteur seul de
66 % à 58 % et dégradé les embeddings par n-grammes (plus de passages proches les uns des autres) ; l'analyseur
rattrape largement cette perte (Recall@3 de 100 % sur la v1). Latence médiane : 5 à 10 ms par question en Python
(conteneur cloud, 2 cœurs), quelques millisecondes dans le navigateur.

### Questions libres

40 questions (`data/eval/questions_libres.json`) écrites par un agent IA qui jouait un visiteur : il avait lu le corpus,
pas les règles ni les jeux de test. 30 ont leur réponse dans le corpus, 10 non. À refaire avec
`node scripts/questions_libres.js --detail`.

| Version | Justes sur 30 | Fausses | Refus à tort | Hors corpus refusées |
|---|---|---|---|---|
| Avant les règles de classement et d'adversaire | 19 | 5 | 6 | 9 sur 10 |
| Après, première mesure | 21 | 2 | 7 | 9 sur 10 |
| Après correction du refus à tort que ces règles avaient créé | 22 | 2 | 6 | 9 sur 10 |

La dernière ligne a vu ces questions : elle est un peu optimiste. Cette version est partie d'un défaut sérieux. À
« Qui est le meilleur buteur de l'Euro ? », la démo citait un joueur à un but, avec une source exacte. **Une phrase bien
sourcée peut répondre à côté.** Un classement vient maintenant de la liste des buteurs du corpus, avec tous les
ex æquo. Un classement que le corpus ne contient pas est refusé.

### Ce que disent ces chiffres, sans les embellir

- **Le 100 % de la v2 est optimiste** : l'analyseur a été mis au point en lisant les échecs de ce jeu. Le chiffre à
  retenir est celui du **jeu réservé (58 sur 59, soit 98 %)**, mesuré sur des questions absentes du réglage. Il s'agit
  de réponses copiées du corpus, sans LLM.
- **Le jeu réservé reprend les gabarits de la v2.** Il mesure la généralisation à d'autres entités et surnoms, pas
  à des formulations entièrement nouvelles : une tournure que les règles ne connaissent pas retombe sur la recherche
  lexicale, qui reste fragile (29 % sur ces questions sans l'analyseur). Un premier essai sur 16 questions tournées
  autrement donnait 8 réponses justes, les 30 questions libres 22 : **le 98 % ne vaut que pour les tournures prévues.**
- **Le seul échec du jeu réservé est une vraie ambiguïté** : Maroc - Croatie s'est joué deux fois au Mondial 2022
  (0 - 0 en poules, 2 - 1 pour la troisième place) et la question ne précise pas lequel.
- **Le refus hors corpus passe à 100 %** parce que l'analyseur connaît la couverture du corpus (compétitions,
  saisons, années) et les informations qu'il ne contient jamais (salaire, transfert, capacité de stade…). Sans lui,
  « Combien de buts Mbappé en Ligue des champions ? » répondait avec ses buts en Ligue 1.

## Limites connues

- **Règles, pas compréhension** : l'analyseur couvre les alias, l'argot et les tournures courantes du foot ; une
  formulation inconnue retombe sur la recherche lexicale. Un LLM avec vérification des citations
  (`configs/llm.yaml`) reste le complément naturel.
- **Matchs répétés** : deux équipes qui se sont affrontées deux fois dans la même compétition (Maroc - Croatie au
  Mondial 2022) demandent une date ou une phase dans la question.
- **Démo navigateur** : les compositions d'équipe (« Titulaires ») ne sont pas dans l'index de la démo, pour garder
  la page sous 500 Kio ; elles le sont en Python.
- **Minutes** : la minute affichée est l'horloge StatsBomb + 1. Un but à 90+3 apparaît comme « 94e minute ».
- **Ligue 1** : les données ouvertes ne contiennent que les matchs du PSG ; les classements ne sont pas calculables.
- **Passes décisives** : ce sont celles de StatsBomb (`goal_assist`), qui peuvent différer des statistiques
  officielles.

## Structure

```text
football_rag/
  corpus.py     StatsBomb JSON -> documents Markdown + front matter YAML + lexique d'alias (data/entities.json)
  meta.py       lecture du front matter ; métadonnées attachées à chaque passage, jamais indexées comme texte
  analyzer.py   analyseur de questions : alias, argot, dates, saisons, phases, hors corpus, comparaisons
                API : extract_filters(question) -> dict, expand_query(question) -> list[str]
  smart.py      couche métier autour de grounded-rag : réécriture, filtres de métadonnées, type de document,
                comparaisons décomposées, équipe ciblée
  evalset.py    jeu v1 (questions modèles, paraphrases, hors corpus)
  evalset_v2.py jeux v2 et réservé (surnoms, argot, comparaisons, temporel, déroulé, hors corpus)
  eval_v2.py    moteur seul vs analyseur, par catégorie
  pipeline.py   configuration football du moteur grounded-rag (BM25 + réponse extractive)
  export.py     export pour la démo (dictionnaire de phrases, métadonnées, règles) + références pour les tests JS
  cli.py        football-rag build | ask | search | eval | eval-v2 | export-demo
demo/           démo navigateur : index.html, football-rag.js (moteur + interface), données, styles
data/corpus/    302 documents générés · data/entities.json : alias
data/eval/      qa.jsonl (v1, 62) · qa_v2.jsonl (146) · qa_v2_holdout.jsonl (71, réservé)
tests/          pytest (corpus, analyseur, couche métier, pipeline, CLI, export) + tests/js (portage JS contre Python)
reports/        rapports d'évaluation hors ligne (v1, v2 avant/après)
```

## Données et licence

Code sous licence MIT. Données : **StatsBomb Open Data** (https://github.com/statsbomb/open-data), utilisées
conformément à leur licence, qui impose de citer StatsBomb comme source ; chaque document du corpus le rappelle.

## Auteur

Amine Oubraim · [LinkedIn](https://www.linkedin.com/in/amine-o-11769a202/) · projets liés :
[grounded-rag](https://github.com/AmineOub-code/grounded-rag) (le moteur RAG),
[football-analyst-agent](https://github.com/AmineOub-code/football-analyst-agent) (agent LLM sur les mêmes données),
[football-analytics-yolo](https://github.com/AmineOub-code/football-analytics-yolo) (vision par ordinateur).

Le code est développé avec des assistants IA.
