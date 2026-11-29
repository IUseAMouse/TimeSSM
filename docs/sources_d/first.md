## Premier groupe : ventes, trafic applicatif, bâtiments simulés (`collect_first.py`)

| Sous-ensemble | Cadence | Détenteur | Licence | Origine | Canaux et rôles | Transformations | Taille (séries, points) | Recoupements écartés |
|---|---|---|---|---|---|---|---|---|
| `freshretail_H` | 1 h | Dingdong (FreshRetailNet-50K) | CC BY 4.0 | `Dingdong-Inc/FreshRetailNet-50K` sur Hugging Face, fichier `data/train.parquet` | `sales` cible ; `discount`, `holiday`, `promotion`, `precipitation`, `temperature`, `humidity`, `wind_level` connus d'avance ; `stock_status` passé | un item par couple magasin-produit, 90 jours de 24 heures ; les colonnes journalières sont répétées sur leur jour ; un jour absent laisse un trou dans tous les canaux | 438 880 séries, 947 980 800 points, 50 000 items | aucun (jeu absent de GIFT-Eval et de fev-bench) |
| `quito_H` | 1 h | Ant Group (corpus Quito) | CC BY 4.0 | `hq-bench/quito-corpus` sur Hugging Face, dossier `v20260315` | `ind_1` à `ind_5`, sans rôle (indicateurs anonymisés) | un item par application, grille régulière du premier au dernier relevé | 59 826 séries, 918 688 056 points, 12 027 items | aucun |
| `quito_10T` | 10 min | idem | CC BY 4.0 | idem | idem | idem | 107 728 séries, 636 026 112 points, 21 779 items | aucun |
| `buildings_weather_comstock_H`, `buildings_weather_resstock_H` | 1 h | NREL (BuildingsBench v2, Buildings-900K) | CC BY 4.0 | seau public `oedi-data-lake`, préfixe `buildings-bench/v2.0.0/BuildingsBench/Buildings-900K/` (soumission OEDI 5859) | `load` cible ; `temperature`, `humidity`, `wind_speed`, `ghi` connus d'avance (météo du comté) | année météo réelle 2018 ; 500 zones tirées par parc (graine 20261129, liste triée), 16 bâtiments par zone ; lignes de charge triées dans le temps ; météo du comté ramenée sur l'horloge de la charge avant la jointure (voir « Pièges ») | mesurée à la fin de la collecte | aucun (bâtiments simulés ; le jeu de test de BuildingsBench n'est pas lu) |

Les séries constantes sont écartées par canal : sur `freshretail_H`, 11 120 canaux sur 450 000 (un indicateur
qui ne change jamais sur 90 jours) ; le manifeste les compte par nom dans `dropped`.

### Pièges d'acquisition

- `quito` : la colonne `item_id` est un entier simple, pas un dictionnaire ; les items sont retrouvés par
  `np.unique`, pas par les indices d'un dictionnaire Arrow.
- `buildings_weather` : **la charge et la météo ne sont pas sur la même horloge.** Le détenteur tient les charges
  en heure normale de l'Est pour tout le pays, chaque ligne datée du début de son heure, et la météo en heure
  normale locale du comté, chaque ligne datée de la fin de son heure (« Weather timestamps are local standard
  time. Convert before joining weather to results. », README des profils de charge). Jointes date pour date,
  un bâtiment de la côte Pacifique recevait la météo de deux heures plus tard, un bâtiment de l'Est celle d'une
  heure plus tôt. `on_one_clock` décale la météo de (retard du comté sur l'Est − 1) heures ; le retard vient de
  `scripts/us_county_clock.csv` (3 145 comtés, fuseau du point intérieur du comté dans le répertoire 2018 du
  Census Bureau, table refaite par `scripts/make_county_clock.py`).
- `buildings_weather` : la conversion est contrôlée à chaque reconstruction par les données elles-mêmes. Pour
  chaque zone, `response_lag` mesure le décalage auquel les écarts de la charge à son heure habituelle suivent le
  mieux ceux de la température (juin à septembre). Avant correction, sur 500 zones du parc tertiaire : +0.72 h à
  l'Est, −0.15 h au Centre, −1.21 h dans les Rocheuses, −2.31 h sur le Pacifique, −4.47 h à Hawaï, soit une heure
  par fuseau. Le sous-ensemble n'est pas écrit si la médiane sort de la valeur mesurée (tertiaire −0.25 h,
  résidentiel −1.0 h) de plus de 0.6 h, ou si l'Ouest et l'Est diffèrent de plus de 0.6 h.
- `buildings_weather` : les lignes de charge ne sont pas rangées dans le temps dans les fichiers ; elles sont
  triées. Les deux horloges sont converties en secondes avant la jointure, et une météo qui couvre moins de 90 %
  des heures de la charge est une erreur, pas une colonne de trous.
- `buildings_weather` : le seau se liste par pages de 1 000 clés ; `bucket_list` les parcourt toutes et trie.

### Non retenues

- Le jeu de test de BuildingsBench (bâtiments réels) : il recoupe des jeux que le corpus tient déjà à l'écart.
