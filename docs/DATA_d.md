# Sources externes, quatrième lot

Le quatrième lot réunit les sources dont les séries viennent en **items** : un site, une centrale, un bassin
versant, un patient, avec sa cible et ce qui la pilote. Chaque série garde son nom, son unité et, quand la source
le dit, son rôle. C'est le lot qui donne au modèle des covariables réelles.

Ce document dit comment le lot est collecté, où chaque source est décrite, ce qui a déjà tourné, et comment une
source entre dans la reconstruction du corpus. La reconstruction complète est décrite dans [CORPUS.md](CORPUS.md).

## Collecter

    python scripts/fetch_sources_d.py --raw $DATA/raw_d2 --out $DATA/ext_d             # les collecteurs validés
    python scripts/fetch_sources_d.py rte_eco2mix caravan --raw ... --out ...         # par nom
    python scripts/fetch_sources_d.py --all --raw ... --out ...                       # tous
    python scripts/fetch_sources_d.py --list                                          # les nommer

- Sans nom, seuls les collecteurs de `scripts/collect_validated.txt` tournent : ce sont ceux que
  `scripts/build_corpus.sh` exécute à l'étape `ext_d`. Un collecteur qui n'y est pas se lance par nom.
- Un sous-ensemble déjà écrit est laissé tel quel. Les téléchargements sont entiers ou absents, et gardés sous
  `--raw` : relancer ne redemande que ce qui manque.
- Un collecteur qui échoue écrit `<nom> FAILED: <erreur>` et les autres continuent. Un fichier de collecteurs qui
  ne se charge pas est nommé `FAILED` à chaque exécution.
- Aucune clé, aucun compte, aucune identité : les requêtes portent le nom de client `corpus-builder/1.0` et rien
  d'autre. Une source qui demande plus n'est pas collectée.
- Dépendances : celles de la reconstruction (voir CORPUS.md), rien de plus. Les archives 7z, les classeurs xlsx
  et les fichiers Zarr sont lus par de petits lecteurs écrits dans les collecteurs.

## Ce qu'un sous-ensemble contient

Quatre fichiers par sous-ensemble dans la racine de sortie, plus une entrée dans `manifest.json` :

| Fichier | Contenu |
|---|---|
| `<nom>.values.npy`, `<nom>.offsets.npy` | les séries bout à bout, en float32, et leurs bornes |
| `<nom>.series.npz` | l'identité (`timessm.sidecar`) : pour chaque item son nom, sa date de début, sa cadence, sa largeur ; pour chaque série son item, son canal, son décalage dans l'item, son nom, son unité, son rôle |
| entrée du manifeste | comptes, cadence, canaux et rôles, canaux écartés par nom (`dropped`), licence, origine |

Règles communes (`scripts/collect_common.py`, `emit_items`) :

- un item tient sur un seul axe de temps régulier ; les trous restent en NaN ;
- chaque canal est stocké coupé entre son premier et son dernier point observé ;
- un canal constant ou de moins de 16 observations est écarté et compté dans `dropped` ;
- une cadence que le corpus ne sait pas lire est refusée à l'écriture, pas des jours plus tard à l'entraînement.

Rôles : `target` (ce qu'on prévoit là), `known` (connu d'avance en pratique : calendrier, tarif, programme,
marée astronomique, géométrie solaire, variable météo dont on a des prévisions), `past` (mesuré à côté, connu
jusqu'à maintenant), `action` (un réglage qu'un opérateur ou un régulateur a choisi), vide quand la source ne le
dit pas. Un rôle n'est jamais deviné.

## Les familles

Chaque famille a son fichier de collecteurs, ses tests (fonctions de lecture testées sur des entrées qui
reproduisent les colonnes réelles, sans réseau) et sa fiche : un tableau par sous-ensemble (cadence, détenteur,
licence telle que lue, origine, canaux et rôles, transformations, taille, recoupements écartés), puis les
« Pièges d'acquisition » et les sources « Non retenues » avec leur raison.

| Famille | Collecteurs | Fiche | Contenu |
|---|---|---|---|
| premier groupe | `scripts/collect_first.py` | [first](sources_d/first.md) | ventes avec promotions et météo, trafic applicatif, bâtiments simulés avec la météo de leur comté |
| réseaux électriques | `scripts/collect_grid.py` | [grid](sources_d/grid.md) | France, Grande-Bretagne, Danemark, Brésil, Australie, Nouvelle-Zélande : charge avec ses prévisions publiées et sa météo, production par filière, unités, réservoirs |
| sites et compteurs | `scripts/collect_sites.py` | [sites](sources_d/sites.md) | bâtiments avec météo de site, parc photovoltaïque, éolien, pompes à chaleur, compteurs communicants, recharge |
| systèmes pilotés | `scripts/collect_control.py` | [control](sources_d/control.md) | sonde spatiale, télémesure de satellites, souffleries, serres, direction automobile, bloc opératoire, glycémie et insuline, puits, supercalculateur |
| hydrologie et flux | `scripts/collect_hydro.py` | [hydro](sources_d/hydro.md) | débits avec forçages et prévisions météo archivées, tours de flux, marées avec prédiction astronomique, rayonnement, neige et sols, houle |
| terre | `scripts/collect_earth.py` | [earth](sources_d/earth.md) | stations météo européennes à 6 et 10 minutes, GHCN, vent solaire et indices géomagnétiques, qualité de l'air, agriculture, gaz à effet de serre |
| transport et villes | `scripts/collect_mobility.py` | [mobility](sources_d/mobility.md) | vols, trains, comptages routiers, métro et bus, taxis, stationnement, appels de service, fret agricole |
| santé et statistiques | `scripts/collect_society.py` | [society](sources_d/society.md) | surveillance hospitalière et eaux usées, statistiques officielles sous le niveau national, positions des opérateurs, dengue, commerce de détail |
| web et calcul | `scripts/collect_web.py` | [web](sources_d/web.md) | pages vues par article, machines virtuelles, stations climatiques, centrales solaires avec prévision, réseau universitaire, mesures d'accès, Tor, jeux |
| partage à l'identique | `scripts/collect_sharealike.py` | [sharealike](sources_d/sharealike.md) | sources sous ODbL ou CC BY-SA, réunies dans un seul module pour pouvoir les retirer d'un bloc |

Les sources à partage à l'identique sont acceptées (décision du 29 novembre 2026). Hors de leur module, deux
sous-ensembles le sont aussi : `care_wind_10T` (`collect_sites.py`) et `caravan_lamah_D` (`collect_hydro.py`).
L'entrée de manifeste de chaque sous-ensemble porte sa licence : `grep -l "SA\|ODbL"` les retrouve.

## Ce qui n'entre pas

Règles fixes, appliquées en code avec un test par exclusion :

- rien de GIFT-Eval ni de fev-bench, ni les mesures voisines de la même grandeur sur la même période. Exemples :
  le réseau du Texas (ERCOT) dans toute source, la rivière Saugeen sous tous ses numéros, les stations
  australiennes de 2015-05 à 2017-04, Jena, la qualité de l'air de Londres et de Pékin de 2017-01 à 2018-06,
  Madrid 2018-2019, l'État de Washington en 2015, les prévisions de charge de RTE avant 2017, les prix danois ;
- pas de série nationale de tête que FRED-MD ou FRED-QD contiennent ;
- pas de source dont les conditions interdisent l'entraînement ou le téléchargement en masse (FRED, FMI, Binance),
  ni de source non commerciale, ni de source sans licence lisible ;
- pas de source qui demande une adresse de contact (BLS), un compte, une clé ou un formulaire.

L'audit par valeur (étape `audit` de la reconstruction) ne trouve que les copies. Deux mesures de la même
grandeur par deux organismes lui échappent : c'est pourquoi ces exclusions sont écrites par nom, source par source.

## Faire entrer un collecteur dans la reconstruction

Un collecteur écrit n'est pas un collecteur validé. La plupart n'ont d'abord tourné que sur des extraits réels,
et leur première exécution complète échoue souvent sur un détail de format que l'extrait ne montrait pas.

1. Lancer la famille dans un dossier d'attente, jamais dans la racine du corpus :
   `python scripts/fetch_sources_d.py <nom> --raw $DATA/raw_d2 --out $DATA/ext_d_stage`.
2. Lire le journal : `grep FAILED`. Corriger le collecteur, ajouter au test l'entrée réelle qui l'a fait échouer,
   relancer (les téléchargements sont en cache).
3. Lire l'entrée du manifeste : nombre d'items et de séries, canaux et rôles attendus, `dropped` (un pilote absent
   de tous les items se voit là, pas dans le nombre de séries).
4. Auditer par valeur contre les deux références :
   `python scripts/audit_overlap.py --gift $DATA/gift_eval --corpus $DATA/ext_d_stage --out ... --verify --all --min-aligned 5`,
   puis de même avec `--gift $DATA/fev_series`.
5. Ajouter le nom à `scripts/collect_validated.txt`, refaire le tableau ci-dessous
   (`python scripts/data_d_status.py`), et relever dans la fiche la taille mesurée à la place de l'estimation.

## État mesuré

Relevé sur la machine de construction le 29 novembre 2026 à 15 h UTC, une heure et demie après le lancement des
familles (`docs/corpus/ext_d.2026-11-29.manifest.json`). `ext_d` : collecteurs validés. `ext_d_stage` : première
exécution complète, pas encore auditée. Les sous-ensembles absents du tableau sont en cours de collecte ou en
échec ; leur taille dans les fiches est une estimation.

| Sous-ensemble | Racine | Cadence | Items | Séries | Points | Rôles présents | Licence |
|---|---|---|---|---|---|---|---|
| `buildings_weather_comstock_H` | ext_d | H | 8000 | 40000 | 350330240 | known, target | CC-BY-4.0 |
| `buildings_weather_resstock_H` | ext_d | H | 8000 | 40000 | 350331008 | known, target | CC-BY-4.0 |
| `freshretail_H` | ext_d | H | 50000 | 438880 | 947980800 | known, past, target | CC-BY-4.0 |
| `quito_10T` | ext_d | 10T | 21779 | 107728 | 636026112 | aucun | CC-BY-4.0 |
| `quito_H` | ext_d | H | 12027 | 59826 | 918688056 | aucun | CC-BY-4.0 |
| `bdg2_sites_H` | ext_d_stage | H | 2022 | 15362 | 267965848 | known, target | CC-BY-4.0 |
| `bdg2_sites_held_H` | ext_d_stage | H | 1031 | 8242 | 144153565 | known, target | CC-BY-4.0 |
| `care_wind_10T` | ext_d_stage | 10T | 36 | 482 | 34447841 | known, past, target | CC-BY-SA-4.0 |
| `causal_chamber_light_S` | ext_d_stage | S | 2 | 28 | 38708 | action, target | CC-BY-4.0 |
| `causal_chamber_wind_S` | ext_d_stage | S | 39 | 638 | 6991663 | action, past, target | CC-BY-4.0 |
| `cdc_nhsn_hospital_W` | ext_d_stage | W | 67 | 2263 | 476787 | past, target | Public Domain U.S. Government |
| `cdc_wastewater_W` | ext_d_stage | W | 3381 | 9441 | 1002950 | past, target | Public Domain U.S. Government |
| `comma_steering_S` | ext_d_stage | S | 56497 | 556429 | 33383067 | action, past, target | MIT |
| `danish_heat_H` | ext_d_stage | H | 3021 | 12084 | 317265420 | past, target | CC-BY-4.0 |
| `delphi_covidcast_county_D` | ext_d_stage | D | 150 | 592 | 776586 | aucun | CC-BY-4.0 |
| `delphi_covidcast_state_D` | ext_d_stage | D | 53 | 1026 | 895303 | aucun | CC-BY-4.0 |
| `dwd_10T` | ext_d_stage | 10T | 160 | 1297 | 1012817374 | aucun | CC-BY-4.0 |
| `eco2mix_metropoles_15T` | ext_d_stage | 15T | 21 | 147 | 33067542 | known, past, target | Licence Ouverte 2.0 (Etalab) |
| `eco2mix_national_30T` | ext_d_stage | 30T | 1 | 41 | 8929264 | known, past, target | Licence Ouverte 2.0 (Etalab) |
| `eco2mix_regional_30T` | ext_d_stage | 30T | 12 | 194 | 38811732 | known, past, target | Licence Ouverte 2.0 (Etalab) |
| `elexon_units_30T` | ext_d_stage | 30T | 117 | 230 | 22271218 | known, target | BMRS Data Open Licence |
| `energinet_area_H` | ext_d_stage | H | 2 | 53 | 8149991 | known, past, target | CC-BY-4.0 |
| `esa_ad_mission1_15T` | ext_d_stage | 15T | 15 | 163 | 5572896 | action, target | CC-BY-3.0-IGO |
| `esa_ad_mission1_5T` | ext_d_stage | 5T | 15 | 592 | 59215968 | action, past, target | CC-BY-3.0-IGO |
| `esa_ad_mission1_T` | ext_d_stage | T | 15 | 733 | 363431288 | action, past, target | CC-BY-3.0-IGO |
| `greenhouse_challenge_2018_5T` | ext_d_stage | 5T | 6 | 196 | 6486034 | action, known, target | CC0-1.0 |
| `greenhouse_challenge_2019_5T` | ext_d_stage | 5T | 6 | 381 | 17874867 | aucun | CC0-1.0 |
| `heapo_15T` | ext_d_stage | 15T | 1407 | 8462 | 548505036 | known, target | CC-BY-4.0 |
| `heapo_D` | ext_d_stage | D | 1284 | 9436 | 6731859 | known, past, target | CC-BY-4.0 |
| `idfm_rail_D` | ext_d_stage | D | 884 | 9199 | 24242133 | target | ODbL-1.0 |
| `idfm_surface_D` | ext_d_stage | D | 2010 | 17334 | 40146432 | target | ODbL-1.0 |
| `iflex_H` | ext_d_stage | H | 5117 | 17318 | 43461504 | known, target | CC-BY-4.0 |
| `mars_express_H` | ext_d_stage | H | 3 | 243 | 4006584 | aucun | CC-BY-4.0 |
| `mars_express_T` | ext_d_stage | T | 3 | 243 | 240395040 | aucun | CC-BY-4.0 |
| `meteofrance_H` | ext_d_stage | H | 959 | 3624 | 250188872 | aucun | etalab-2.0 |
| `meteofrance_rain_6T` | ext_d_stage | 6T | 711 | 711 | 702606639 | aucun | etalab-2.0 |
| `meteoswiss_10T` | ext_d_stage | 10T | 80 | 600 | 434626258 | aucun | CC-BY-4.0 |
| `neso_frequency_10S` | ext_d_stage | 10S | 1 | 1 | 40495680 | target | NESO Open Data Licence v1.0 |
| `odisse_urgences_sos_W` | ext_d_stage | W | 707 | 12741 | 3881977 | target | Licence Ouverte 2.0 |
| `odre_gas_regional_H` | ext_d_stage | H | 13 | 76 | 7091468 | known, past, target | Licence Ouverte 2.0 (Etalab) |
| `ons_plant_H` | ext_d_stage | H | 1181 | 1469 | 94666547 | known, target | CC-BY |
| `ons_reservoir_D` | ext_d_stage | D | 178 | 2515 | 26487041 | action, past, target | CC-BY |
| `ons_subsystem_D` | ext_d_stage | D | 4 | 16 | 157244 | past, target | CC-BY |
| `ons_subsystem_H` | ext_d_stage | H | 5 | 30 | 6884956 | past, target | CC-BY |
| `paris_bikes_H` | ext_d_stage | H | 161 | 161 | 6252434 | target | ODbL-1.0 |
| `pvdaq_fleet_15T` | ext_d_stage | 15T | 40 | 175 | 5073459 | known, past, target | CC-BY-4.0 |
| `pvdaq_fleet_5T` | ext_d_stage | 5T | 89 | 179 | 14213800 | known, past, target | CC-BY-4.0 |
| `pvdaq_fleet_T` | ext_d_stage | T | 67 | 211 | 86783585 | known, past, target | CC-BY-4.0 |
| `rki_emergency_D` | ext_d_stage | D | 23 | 159 | 402098 | past, target | CC-BY-4.0 |
| `rki_icu_district_D` | ext_d_stage | D | 396 | 1891 | 3567349 | past, target | CC-BY-4.0 |
| `rki_icu_state_D` | ext_d_stage | D | 16 | 160 | 388470 | past, target | CC-BY-4.0 |
| `rki_sari_W` | ext_d_stage | W | 7 | 12 | 6133 | target | CC-BY-4.0 |
| `rki_wastewater_W` | ext_d_stage | W | 169 | 1072 | 120742 | past, target | CC-BY-4.0 |

Total : 53 sous-ensembles, 1385086 séries, 8178765468 points.

Échecs de la première exécution, à cette heure :

| Collecteur | Erreur | État |
|---|---|---|
| `neso_gb` | une colonne de dates écrite de plusieurs façons (`2019-12-2` parmi des dates ISO complètes) | corrigé, relancé |
| `esa_anomaly` | un canal dont le fichier ne contient aucune colonne numérique | corrigé (canal écarté et nommé), relancé |
| `energinet` | HTTP 504 du service | à relancer |
| `paris_road` | une archive compressée par une méthode que `zipfile` ne lit pas | à corriger |
| `hill_of_towie` | une date sans heure (`2017-07-01`) dans une colonne d'horodates | à corriger |

## Ce que cette collecte a appris

- **Deux tables d'une même source peuvent ne pas partager leur horloge.** Les charges des bâtiments simulés sont
  en heure normale de l'Est pour tout le pays, leur météo en heure normale locale : jointes date pour date, les
  heures se retrouvaient toutes et la météo était décalée de −1 à +2 heures selon le fuseau. Détail, mesure et
  garde-fou dans la [fiche du premier groupe](sources_d/first.md). Règle retenue : lire la documentation de
  l'horloge de chaque table avant une jointure, et vérifier la jointure par les données (un décalage physique
  attendu, mesuré à chaque reconstruction).
- **Une réponse vide n'est pas un fichier.** Un hôte qui freine un robot répond 202 sans corps ; le fichier vide
  était gardé et lu comme une source sans données. `download` la refuse et réessaie.
- **Un échantillon ne montre pas tous les formats.** Dates écrites de quatre façons dans une même série de
  fichiers, séparateurs de milliers, colonnes renommées d'une année à l'autre : toute valeur illisible doit lever
  une erreur, jamais devenir un trou.
- **Les limites de débit se respectent à la première réponse 429.** Deux scripts d'exploration ont continué après
  un refus (ONS britannique, Energinet). Les collecteurs s'arrêtent au premier refus ; `uk_ons` n'a jamais tourné
  en entier et doit être repris avec cette prudence.
