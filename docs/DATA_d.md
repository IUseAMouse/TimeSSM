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

### BOOM (règle du 2 décembre 2026)

Depuis le 2 décembre 2026, une série entre dès qu'elle ne fuit pas directement sur un jeu de test. BOOM
(`Datadog/BOOM`, Apache-2.0, 2 807 jeux, 350.6 M de points) entre donc, sous trois exclusions écrites dans
`collect_web.py` et vérifiées par un test :

- les 15 jeux que fev-bench évalue (`BOOM_HELD`, ses tâches `boomlet_*`) : 2.9 % des points ;
- 144 jumeaux (`BOOM_TWINS`) : 15.2 % des points. Retirer les 15 jeux ne suffit pas, BOOM contient leurs copies,
  leurs moyennes et leurs sources plus fines sous d'autres numéros (`ds-1064-5T` reprend les 21 lignes de
  `ds-1062-5T`). Mesure : pour chaque jeu qui recouvre un jeu tenu à l'écart dans le temps, les deux sont moyennés
  sur la cadence la plus grossière aux dates communes ; un jeu est un jumeau si une de ses lignes est corrélée à
  une ligne tenue à l'écart à 0.98 ou plus en niveau, ou à 0.9 ou plus sur les variations d'un pas au suivant.
  Les seuils sont un choix : à 0.9 en niveau ou 0.5 sur les variations, 1 130 jeux sortiraient, dont la plupart ne
  partagent qu'un cycle journalier. Un jeu à 10 secondes ne recouvre un jeu horaire que sur 45 cellules : cette
  mesure ne le compare pas, la troisième exclusion le couvre ;
- toute valeur datée dans une fenêtre de test de fev-bench sur ces 15 jeux (`BOOM_TEST`, 82.5 jours en six
  périodes de juin 2024 à janvier 2025), un pas de marge de chaque côté, dans tous les jeux : 31.3 % des points,
  287 jeux en entier. Un jeu devient un item par tronçon hors de ces périodes ; les séries horaires et
  journalières y perdent leur longueur (médiane 252 et 43 points).

Il reste 50 700 séries et 175.4 M de points dans 2 350 jeux (dossier d'attente `ext_e_stage`) :

| Sous-ensemble | Cadence | Items | Séries | Points |
|---|---|---|---|---|
| `boom_10S` | 10S | 297 | 3514 | 55456778 |
| `boom_T` | T | 374 | 3374 | 49546350 |
| `boom_5T` | 5T | 1053 | 10516 | 49032081 |
| `boom_30T` | 30T | 1882 | 13972 | 14601433 |
| `boom_H` | H | 1792 | 12225 | 6405877 |
| `boom_D` | D | 771 | 7099 | 314164 |

Contrôles du 2 décembre : relecture indépendante du dossier (`boom_dates_check.py`, aucune série d'un jeu tenu à
l'écart ou d'un jumeau, aucune valeur datée à moins d'un pas d'une période de test) ; audit par valeur contre
GIFT-Eval et fev-bench, 7 séries de `boom_10S` signalées à 5-8 fenêtres, toutes sur deux rampes d'interpolation
jointes par un coude (rapport constant avec la série de test, cadences de 10 secondes contre 15 minutes ou une
heure) : des coïncidences, retirées à la fusion comme toute série signalée. Les autres sources d'observabilité
des jeux de test (Redset, Bitbrains, BizITObs) restent hors du corpus.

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

Relevé sur la machine de construction le 1er décembre 2026 à 14 h UTC, à la clôture de la collecte
(`docs/corpus/ext_d.2026-12-01.manifest.json`) : la racine validée `ext_d`, après la promotion de 106 collecteurs,
et le dossier d'attente `ext_d_stage`. Chaque collecteur promu a tourné en entier, son manifeste a été lu, ses
séries ont été auditées par valeur contre GIFT-Eval et fev-bench (`audit_overlap.py`) et ses canaux contrôlés pour
l'alignement (`audit_alignment.py`). Le cache brut des 91 premiers a été supprimé de la machine : une
reconstruction le retélécharge.

| Sous-ensemble | Racine | Cadence | Items | Séries | Points | Rôles présents | Licence |
|---|---|---|---|---|---|---|---|
| `aemo_region_5T` | ext_d | 5T | 5 | 54 | 59971254 | known, past, target | AEMO Copyright Permissions (use for any purpose, with attribution) |
| `aemo_unit_5T` | ext_d | 5T | 587 | 587 | 418204010 | target | AEMO Copyright Permissions (use for any purpose, with attribution) |
| `agtransport_barge_counts_W` | ext_d | W | 15 | 15 | 16581 | target | Public Domain (U.S. Government work) |
| `agtransport_barge_grain_W` | ext_d | W | 28 | 28 | 26564 | target | Public Domain (U.S. Government work) |
| `agtransport_barge_rates_W` | ext_d | W | 7 | 21 | 25035 | past, target | Public Domain (U.S. Government work) |
| `agtransport_coal_trains_W` | ext_d | W | 15 | 29 | 14616 | known, target | Public Domain (U.S. Government work) |
| `agtransport_export_sales_W` | ext_d | W | 324 | 933 | 914364 | past, target | Public Domain (U.S. Government work) |
| `agtransport_grain_car_orders_W` | ext_d | W | 125 | 417 | 194536 | past, target | Public Domain (U.S. Government work) |
| `agtransport_grain_inspections_W` | ext_d | W | 78 | 78 | 142512 | target | Public Domain (U.S. Government work) |
| `agtransport_grain_prices_W` | ext_d | W | 53 | 53 | 41676 | target | Public Domain (U.S. Government work) |
| `agtransport_rail_carloads_W` | ext_d | W | 367 | 367 | 158104 | target | Public Domain (U.S. Government work) |
| `agtransport_shuttle_turns_W` | ext_d | W | 21 | 35 | 14133 | known, target | Public Domain (U.S. Government work) |
| `agtransport_truck_rates_W` | ext_d | W | 2197 | 4222 | 1054895 | past, target | Public Domain (U.S. Government work) |
| `agtransport_truck_volumes_D` | ext_d | D | 2621 | 2621 | 10271630 | target | Public Domain (U.S. Government work) |
| `agtransport_vessel_loading_W` | ext_d | W | 3 | 5 | 7284 | past, target | Public Domain (U.S. Government work) |
| `azure_vm_2019_5T` | ext_d | 5T | 19371 | 58110 | 106010870 | aucun | CC-BY-4.0 |
| `bdg2_sites_H` | ext_d | H | 2022 | 15362 | 267965848 | known, target | CC-BY-4.0 |
| `bdg2_sites_held_H` | ext_d | H | 1031 | 8242 | 144153565 | known, target | CC-BY-4.0 |
| `buildings_weather_comstock_H` | ext_d | H | 8000 | 40000 | 350330240 | known, target | CC-BY-4.0 |
| `buildings_weather_resstock_H` | ext_d | H | 8000 | 40000 | 350331008 | known, target | CC-BY-4.0 |
| `camelsh_H` | ext_d | H | 989 | 4945 | 900168670 | known, target | CC-BY-4.0 |
| `caravan_camels_D` | ext_d | D | 671 | 4026 | 44675277 | known, target | CC-BY-4.0 |
| `caravan_camelsaus_D` | ext_d | D | 561 | 3529 | 57323009 | known, target | CC-BY-4.0 |
| `caravan_camelsbr_D` | ext_d | D | 870 | 7233 | 65881087 | known, target | CC-BY-4.0 |
| `caravan_camelsch_D` | ext_d | D | 288 | 2564 | 21152755 | known, target | CC-BY-4.0 |
| `caravan_camelscl_D` | ext_d | D | 505 | 4120 | 30766853 | known, target | CC-BY-4.0 |
| `caravan_camelsde_D` | ext_d | D | 1887 | 9435 | 161716940 | known, target | CC-BY-4.0 |
| `caravan_camelsdk_D` | ext_d | D | 308 | 2260 | 16481863 | known, target | CC-BY-4.0 |
| `caravan_camelses_D` | ext_d | D | 269 | 2364 | 14737091 | known, target | CC-BY-4.0 |
| `caravan_camelsgb_D` | ext_d | D | 671 | 3355 | 44522555 | known, target | OGL-UK-3.0 |
| `caravan_grdc_D` | ext_d | D | 1470 | 11472 | 147276756 | known, target | CC-BY-4.0 |
| `caravan_hysets_D` | ext_d | D | 12150 | 81840 | 537769487 | known, target | CC-BY-4.0 |
| `caravan_il_D` | ext_d | D | 95 | 842 | 8675652 | known, target | CC-BY-4.0 |
| `caravan_lamah_D` | ext_d | D | 859 | 7678 | 57243752 | known, target | CC-BY-SA-4.0 |
| `care_wind_10T` | ext_d | 10T | 36 | 482 | 34442927 | known, past, target | CC-BY-SA-4.0 |
| `causal_chamber_light_S` | ext_d | S | 2 | 28 | 38708 | action, target | CC-BY-4.0 |
| `causal_chamber_wind_S` | ext_d | S | 39 | 638 | 6991663 | action, past, target | CC-BY-4.0 |
| `cdc_nhsn_hospital_W` | ext_d | W | 67 | 2263 | 476787 | past, target | Public Domain U.S. Government |
| `cdc_wastewater_W` | ext_d | W | 3381 | 9441 | 1002950 | past, target | Public Domain U.S. Government |
| `cdip_waves_30T` | ext_d | 30T | 197 | 979 | 135959313 | past, target | CDIP terms: may be redistributed and used without restriction |
| `census_bfs_state_W` | ext_d | W | 51 | 204 | 221748 | past, target | US government work (public domain) |
| `census_permits_place_M` | ext_d | M | 19840 | 54791 | 14735709 | past, target | US government work (public domain) |
| `cesnet_ip_10T` | ext_d | 10T | 521 | 4481 | 166463798 | known | CC-BY-4.0 |
| `cesnet_ip_H` | ext_d | H | 570 | 6114 | 36629634 | known | CC-BY-4.0 |
| `cesnet_subnets_10T` | ext_d | 10T | 506 | 9170 | 364300081 | known | CC-BY-4.0 |
| `cesnet_subnets_H` | ext_d | H | 546 | 10206 | 67697496 | known | CC-BY-4.0 |
| `cftc_cot_W` | ext_d | W | 763 | 12904 | 5612895 | aucun | Public domain (CFTC) |
| `ckw_meters_15T` | ext_d | 15T | 9868 | 9868 | 255848985 | target | CC-BY-4.0 |
| `comma_steering_S` | ext_d | S | 56497 | 556429 | 33383067 | action, past, target | MIT |
| `coops_tides_6T` | ext_d | 6T | 40 | 173 | 45213530 | known, past, target | public domain (US Government work) |
| `d1namo_5T` | ext_d | 5T | 9 | 30 | 24229 | action, target | CC-BY-SA-4.0 |
| `danish_dma_H` | ext_d | H | 3 | 6 | 210384 | past, target | CC-BY-4.0 |
| `danish_heat_H` | ext_d | H | 3021 | 12084 | 317265420 | past, target | CC-BY-4.0 |
| `delphi_covidcast_county_D` | ext_d | D | 150 | 592 | 776586 | aucun | CC-BY-4.0 |
| `delphi_covidcast_state_D` | ext_d | D | 53 | 1026 | 895303 | aucun | CC-BY-4.0 |
| `drammen_buildings_H` | ext_d | H | 45 | 291 | 10194666 | known, target | CC-BY-4.0 |
| `dwd_10T` | ext_d | 10T | 160 | 1297 | 1012817374 | aucun | CC-BY-4.0 |
| `ea_flow_15T` | ext_d | 15T | 200 | 395 | 54277180 | known, target | OGL-UK-3.0 |
| `ea_groundwater_H` | ext_d | H | 150 | 287 | 9025041 | known, target | OGL-UK-3.0 |
| `ea_level_15T` | ext_d | 15T | 150 | 297 | 39339687 | known, target | OGL-UK-3.0 |
| `eco2mix_metropoles_15T` | ext_d | 15T | 21 | 147 | 33067542 | known, past, target | Licence Ouverte 2.0 (Etalab) |
| `eco2mix_national_30T` | ext_d | 30T | 1 | 41 | 8929264 | known, past, target | Licence Ouverte 2.0 (Etalab) |
| `eco2mix_regional_30T` | ext_d | 30T | 12 | 194 | 38811732 | known, past, target | Licence Ouverte 2.0 (Etalab) |
| `eea_air_H` | ext_d | H | 2135 | 9100 | 688830673 | aucun | CC-BY-4.0 |
| `elexon_units_30T` | ext_d | 30T | 117 | 230 | 22271218 | known, target | BMRS Data Open Licence |
| `emi_hydro_D` | ext_d | D | 50 | 110 | 2910177 | aucun | CC-BY-4.0 |
| `emi_node_30T` | ext_d | 30T | 322 | 435 | 163394869 | aucun | CC-BY-4.0 |
| `energinet_area_H` | ext_d | H | 2 | 53 | 8149991 | known, past, target | CC-BY-4.0 |
| `energinet_gridarea_H` | ext_d | H | 35 | 35 | 1681560 | target | CC-BY-4.0 |
| `energinet_industry_H` | ext_d | H | 34 | 34 | 1731341 | target | CC-BY-4.0 |
| `esa_ad_mission1_15T` | ext_d | 15T | 15 | 163 | 5572896 | action, target | CC-BY-3.0-IGO |
| `esa_ad_mission1_5T` | ext_d | 5T | 15 | 592 | 59215968 | action, past, target | CC-BY-3.0-IGO |
| `esa_ad_mission1_T` | ext_d | T | 15 | 733 | 363431288 | action, past, target | CC-BY-3.0-IGO |
| `esa_ad_mission2_15T` | ext_d | 15T | 4 | 36 | 1103328 | action, past | CC-BY-3.0-IGO |
| `esa_ad_mission2_T` | ext_d | T | 4 | 352 | 160742119 | aucun | CC-BY-3.0-IGO |
| `faostat_forestry_A` | ext_d | A | 15404 | 47199 | 1675557 | aucun | CC-BY-4.0 |
| `faostat_prices_A` | ext_d | A | 12314 | 23956 | 752311 | aucun | CC-BY-4.0 |
| `faostat_prices_M` | ext_d | M | 3734 | 3734 | 496232 | aucun | CC-BY-4.0 |
| `faostat_production_A` | ext_d | A | 20105 | 46195 | 2429301 | aucun | CC-BY-4.0 |
| `faostat_trade_A` | ext_d | A | 64225 | 211793 | 10543155 | aucun | CC-BY-4.0 |
| `fluxnet_30T` | ext_d | 30T | 424 | 4063 | 496420418 | known, target | CC-BY-4.0 |
| `fluxnet_H` | ext_d | H | 9 | 82 | 13661244 | known, target | CC-BY-4.0 |
| `freshretail_H` | ext_d | H | 50000 | 438880 | 947980800 | known, past, target | CC-BY-4.0 |
| `geosphere_10T` | ext_d | 10T | 120 | 944 | 493864143 | aucun | CC-BY-4.0 |
| `german_industry_15T` | ext_d | 15T | 50 | 50 | 1750920 | target | CC-BY-4.0 |
| `ghcnd_D` | ext_d | D | 4000 | 17726 | 572921312 | aucun | Public domain (NOAA NCEI, no licence named) |
| `ghcnh_H` | ext_d | H | 1491 | 6640 | 554712491 | aucun | CC0-1.0 |
| `gml_baseline_5T` | ext_d | 5T | 5 | 40 | 23136773 | known, past, target | CC0-1.0 (NOAA policy as the SURFRAD readme states it) |
| `gml_flask_M` | ext_d | M | 97 | 521 | 134531 | aucun | CC0-1.0 |
| `gml_insitu_H` | ext_d | H | 5 | 9 | 2547174 | aucun | CC0-1.0 |
| `goiener_1_H` | ext_d | H | 4989 | 5169 | 166370259 | past, target | CC-BY-4.0 |
| `goiener_2_H` | ext_d | H | 4980 | 5169 | 165746588 | past, target | CC-BY-4.0 |
| `goiener_3_H` | ext_d | H | 4981 | 5159 | 167234988 | past, target | CC-BY-4.0 |
| `goiener_4_H` | ext_d | H | 4984 | 5149 | 167733251 | past, target | CC-BY-4.0 |
| `goiener_5_H` | ext_d | H | 4977 | 5106 | 163916333 | past, target | CC-BY-4.0 |
| `goiener_6_H` | ext_d | H | 3888 | 4040 | 130953635 | past, target | CC-BY-4.0 |
| `greenhouse_challenge_2018_5T` | ext_d | 5T | 6 | 196 | 6486034 | action, known, target | CC0-1.0 |
| `greenhouse_challenge_2019_5T` | ext_d | 5T | 6 | 381 | 17874867 | aucun | CC0-1.0 |
| `hai_S` | ext_d | S | 28 | 1698 | 292398604 | aucun | CC-BY-SA-4.0 |
| `heapo_15T` | ext_d | 15T | 1407 | 8462 | 548505036 | known, target | CC-BY-4.0 |
| `heapo_D` | ext_d | D | 1284 | 9436 | 6731859 | known, past, target | CC-BY-4.0 |
| `hill_of_towie_10T` | ext_d | 10T | 21 | 336 | 175642320 | known, past, target | CC-BY-4.0 |
| `iblend_T` | ext_d | T | 12 | 90 | 196076737 | known, past, target | CC0-1.0 |
| `idfm_rail_D` | ext_d | D | 884 | 9199 | 24242133 | target | ODbL-1.0 |
| `idfm_surface_D` | ext_d | D | 2010 | 17334 | 40146432 | target | ODbL-1.0 |
| `iflex_H` | ext_d | H | 5117 | 17318 | 43461504 | known, target | CC-BY-4.0 |
| `liander2024_15T` | ext_d | 15T | 55 | 1265 | 44430563 | known, past, target | CC-BY-4.0 |
| `m100_nodes_15T` | ext_d | 15T | 107 | 1605 | 143692500 | past, target | CC-BY-4.0 |
| `mars_express_H` | ext_d | H | 3 | 243 | 4006584 | aucun | CC-BY-4.0 |
| `mars_express_T` | ext_d | T | 3 | 243 | 240395040 | aucun | CC-BY-4.0 |
| `meteofrance_H` | ext_d | H | 959 | 3624 | 250188872 | aucun | etalab-2.0 |
| `meteofrance_rain_6T` | ext_d | 6T | 711 | 711 | 702606639 | aucun | etalab-2.0 |
| `meteoswiss_10T` | ext_d | 10T | 80 | 600 | 434626258 | aucun | CC-BY-4.0 |
| `mimic3_numerics_T` | ext_d | T | 4588 | 34968 | 107852621 | aucun | ODbL-1.0 |
| `mlab_ndt_D` | ext_d | D | 517 | 7216 | 10625492 | aucun | CC0-1.0 |
| `mta_bridges_tunnels_D` | ext_d | D | 10 | 20 | 146100 | known, target | OPEN-NY Terms of Use |
| `mta_bridges_tunnels_H` | ext_d | H | 20 | 58 | 3676248 | known, target | OPEN-NY Terms of Use |
| `mta_bus_H` | ext_d | H | 403 | 806 | 46988448 | past, target | OPEN-NY Terms of Use |
| `mta_subway_H` | ext_d | H | 428 | 856 | 73519420 | past, target | OPEN-NY Terms of Use |
| `nantes_bikes_H` | ext_d | H | 68 | 136 | 7189646 | known, target | ODbL-1.0 |
| `nantes_park_and_ride_H` | ext_d | H | 24 | 120 | 5449746 | target | ODbL-1.0 |
| `nantes_parking_H` | ext_d | H | 32 | 154 | 9456207 | target | ODbL-1.0 |
| `nass_condition_W` | ext_d | W | 537 | 7562 | 4945638 | known | Public domain (USDA NASS) |
| `nass_prices_A` | ext_d | A | 2574 | 2574 | 134745 | aucun | Public domain (USDA NASS) |
| `nass_prices_M` | ext_d | M | 1610 | 1610 | 763782 | aucun | Public domain (USDA NASS) |
| `nass_progress_W` | ext_d | W | 755 | 6428 | 5160519 | aucun | Public domain (USDA NASS) |
| `neso_frequency_10S` | ext_d | 10S | 1 | 1 | 40495680 | target | NESO Open Data Licence v1.0 |
| `neso_gb_30T` | ext_d | 30T | 1 | 35 | 9097488 | known, past, target | NESO Open Data Licence v1.0 |
| `norway_crisis_H` | ext_d | H | 1141 | 2287 | 30232536 | known, past, target | CC-BY-4.0 |
| `nrel_solar_5T` | ext_d | 5T | 4876 | 4876 | 512565120 | aucun | NLR data notice (free use and copy, credit to DOE/NLR/Alliance) |
| `nrel_solar_H` | ext_d | H | 4876 | 14628 | 128130197 | known, target | NLR data notice (free use and copy, credit to DOE/NLR/Alliance) |
| `ntd_ridership_M` | ext_d | M | 2203 | 8648 | 1539994 | known, target | Public Domain (U.S. Government work) |
| `nyc_311_inquiries_D` | ext_d | D | 3018 | 3018 | 8500720 | target | NYC Open Data (no restrictions on use) |
| `nyc_311_requests_D` | ext_d | D | 186 | 740 | 3395239 | target | NYC Open Data (no restrictions on use) |
| `nyc_ems_dispatch_D` | ext_d | D | 76 | 322 | 2230489 | target | NYC Open Data (no restrictions on use) |
| `nyc_nypd_calls_D` | ext_d | D | 224 | 892 | 2715346 | target | NYC Open Data (no restrictions on use) |
| `nyc_tlc_fhv_H` | ext_d | H | 263 | 263 | 13241080 | target | NYC Open Data (no restrictions on use) |
| `nyc_tlc_fhvhv_H` | ext_d | H | 263 | 525 | 30658001 | past, target | NYC Open Data (no restrictions on use) |
| `nyc_tlc_green_H` | ext_d | H | 263 | 523 | 57356616 | past, target | NYC Open Data (no restrictions on use) |
| `nyc_tlc_yellow_H` | ext_d | H | 265 | 530 | 72449825 | past, target | NYC Open Data (no restrictions on use) |
| `odisse_urgences_sos_W` | ext_d | W | 707 | 12741 | 3881977 | target | Licence Ouverte 2.0 |
| `odre_gas_regional_H` | ext_d | H | 13 | 76 | 7091468 | known, past, target | Licence Ouverte 2.0 (Etalab) |
| `omni_H` | ext_d | H | 1 | 13 | 6707750 | past, target | CC0-1.0 (NASA SPDF); CC-BY-4.0 (GFZ indices) |
| `omni_T` | ext_d | T | 45 | 487 | 253282185 | past, target | CC0-1.0 (NASA SPDF); CC-BY-4.0 (GFZ indices) |
| `ons_plant_H` | ext_d | H | 1181 | 1469 | 94666547 | known, target | CC-BY |
| `ons_reservoir_D` | ext_d | D | 178 | 2515 | 26487041 | action, past, target | CC-BY |
| `ons_subsystem_D` | ext_d | D | 4 | 16 | 157244 | past, target | CC-BY |
| `ons_subsystem_H` | ext_d | H | 5 | 30 | 6884956 | past, target | CC-BY |
| `opendengue_M` | ext_d | M | 5279 | 5279 | 730076 | target | CC-BY-4.0 |
| `opendengue_W` | ext_d | W | 6702 | 6702 | 3723763 | target | CC-BY-4.0 |
| `paris_bikes_H` | ext_d | H | 161 | 161 | 6252434 | target | ODbL-1.0 |
| `paris_multimodal_H` | ext_d | H | 427 | 2513 | 26704100 | target | ODbL-1.0 |
| `paris_road_H` | ext_d | H | 1313 | 2415 | 285614178 | past, target | ODbL-1.0 |
| `petrobras_3w_S` | ext_d | S | 200 | 1363 | 208458114 | past, target | CC-BY-4.0 |
| `pvdaq_fleet_15T` | ext_d | 15T | 40 | 175 | 5073459 | known, past, target | CC-BY-4.0 |
| `pvdaq_fleet_5T` | ext_d | 5T | 89 | 177 | 14095158 | known, past, target | CC-BY-4.0 |
| `pvdaq_fleet_T` | ext_d | T | 67 | 211 | 86720080 | known, past, target | CC-BY-4.0 |
| `quito_10T` | ext_d | 10T | 21779 | 107728 | 636026112 | aucun | CC-BY-4.0 |
| `quito_H` | ext_d | H | 12027 | 59826 | 918688056 | aucun | CC-BY-4.0 |
| `rail_be_infrabel_D` | ext_d | D | 717 | 2118 | 7209614 | known, target | CC0-1.0 |
| `rail_fi_digitraffic_D` | ext_d | D | 459 | 1544 | 5028168 | known, target | CC-BY-4.0 |
| `rail_nl_rdt_D` | ext_d | D | 619 | 2413 | 6132661 | known, target | CC-BY-4.0 |
| `rennes_bikes_H` | ext_d | H | 3 | 3 | 165846 | target | ODbL-1.0 |
| `rki_emergency_D` | ext_d | D | 23 | 159 | 402098 | past, target | CC-BY-4.0 |
| `rki_icu_district_D` | ext_d | D | 396 | 1891 | 3567349 | past, target | CC-BY-4.0 |
| `rki_icu_state_D` | ext_d | D | 16 | 160 | 388470 | past, target | CC-BY-4.0 |
| `rki_sari_W` | ext_d | W | 7 | 12 | 6133 | target | CC-BY-4.0 |
| `rki_wastewater_W` | ext_d | W | 169 | 1072 | 120742 | past, target | CC-BY-4.0 |
| `seattle_parking_15T` | ext_d | 15T | 200 | 249 | 32806573 | known, target | Public Domain |
| `sgcc_renewables_15T` | ext_d | 15T | 14 | 122 | 8262088 | known, target | CC0-1.0 |
| `sgsc_30T` | ext_d | 30T | 13731 | 27388 | 654803656 | known, past, target | CC-BY-3.0-AU |
| `solrad_5T` | ext_d | 5T | 7 | 28 | 17661312 | known, target | CC0-1.0 |
| `statcan_bulk_D` | ext_d | D | 6040 | 6040 | 17185088 | aucun | Statistics Canada Open Licence |
| `statcan_bulk_M` | ext_d | M | 737407 | 737407 | 216519525 | aucun | Statistics Canada Open Licence |
| `statcan_bulk_Q` | ext_d | Q | 166948 | 166948 | 13056522 | aucun | Statistics Canada Open Licence |
| `statcan_bulk_W` | ext_d | W | 10883 | 10883 | 16955417 | aucun | Statistics Canada Open Licence |
| `steam_H` | ext_d | H | 1998 | 4950 | 80800359 | known, target | CC-BY-4.0 |
| `steam_players_5T` | ext_d | 5T | 999 | 999 | 279580979 | aucun | CC-BY-4.0 |
| `surfrad_5T` | ext_d | 5T | 7 | 56 | 35352576 | known, past, target | CC0-1.0 |
| `t1d_azt1d_5T` | ext_d | 5T | 25 | 99 | 1102138 | action, target | CC-BY-4.0 |
| `t1d_hupa_ucm_5T` | ext_d | 5T | 25 | 165 | 2128314 | action, past, target | CC-BY-4.0 |
| `t1d_uom_5T` | ext_d | 5T | 17 | 62 | 1529660 | action, target | CC-BY-4.0 |
| `tmas_H` | ext_d | H | 18216 | 18216 | 1010733264 | target | Public Domain (U.S. Government work) |
| `tor_network_D` | ext_d | D | 715 | 2045 | 2288127 | aucun | CC0-1.0 |
| `tor_users_D` | ext_d | D | 261 | 516 | 2755745 | aucun | CC0-1.0 |
| `uci_online_retail_D` | ext_d | D | 4526 | 8288 | 4234848 | past, target | CC-BY-4.0 |
| `uk_crime_district_M` | ext_d | M | 358 | 5707 | 897782 | target | Open Government Licence v3.0 |
| `uk_crime_force_M` | ext_d | M | 45 | 720 | 112803 | target | Open Government Licence v3.0 |
| `urbanev_H` | ext_d | H | 275 | 2000 | 8688000 | known, target | CC0-1.0 |
| `uscrn_H` | ext_d | H | 237 | 1497 | 160087543 | known, past, target | public domain (US Government work) |
| `ushcn_D` | ext_d | D | 1218 | 6025 | 228377663 | aucun | CC-BY-4.0 |
| `vitaldb_10S` | ext_d | 10S | 400 | 8856 | 9514168 | action, past, target | CC-BY-4.0 |
| `wfp_food_prices_M` | ext_d | M | 2964 | 51157 | 3929532 | aucun | CC-BY-3.0-IGO |
| `wiki_daily_100k_D` | ext_d | D | 100000 | 100000 | 274100000 | aucun | CC0-1.0 |
| `wikipedia_articles_D` | ext_d | D | 190000 | 190000 | 92530000 | aucun | CC0-1.0 |
| `census_eits_M` | ext_d_stage | M | 237 | 1217 | 376932 | aucun | US government work (public domain) |
| `census_eits_Q` | ext_d_stage | Q | 273 | 3930 | 402567 | aucun | US government work (public domain) |

Total : 197 sous-ensembles, 3596573 séries, 22227978900 points.

Ce que l'audit par valeur a signalé sur ces sous-ensembles (la fusion retire les séries signalées) :

| Sous-ensemble | Séries signalées | Jeu de test | Lecture |
|---|---|---|---|
| `statcan_bulk_M` | 144 + 8 sur 737 407 | M4 mensuel, FRED-MD | copies (jusqu'à 205 fenêtres alignées) |
| `statcan_bulk_Q` | 51 + 2 sur 166 948 | M4 trimestriel, consommation américaine | copies |
| `census_permits_place_M` | 9 sur 54 791 | M4 mensuel | copies |
| `faostat_production_A` | 6 sur 46 195 | M4 annuel | copies |
| 37 autres sous-ensembles | 1 à 56 chacun | divers | coïncidences à 5-9 fenêtres |

Pas retenus dans ce lot (la collecte est close ; un lot suivant peut les reprendre) :

| Collecteur | État |
|---|---|
| `census_indicators` | écrit, laissé dans le dossier d'attente : 198 de ses 1 217 séries mensuelles sont des copies de M4 mensuel ; une source dont un sixième est un jeu de test peut en contenir des versions révisées que l'audit par valeur ne voit pas |
| `trafikkdata` | l'interface a coupé une fenêtre de réponses (« window w7 was cut by the API ») : le collecteur s'arrête plutôt que d'écrire des trous |
| `scats_victoria` | aucun des 1 096 fichiers journaliers attendus dans les archives annuelles : leur arborescence a changé |
| `irish_meters` | trois écritures de date dans la même source ; corrigé, pas relancé avec succès |
| `bts_ontime` | 348 fichiers reçus sur 468 |
| `nuuka_helsinki`, `energinet_municipalities` | erreurs 500 et 504 du service à chaque passage |
| `snotel`, `scan` | refus 403 du service : non contourné |
| `uk_ons` | jamais lancé : le service a limité les requêtes pendant l'exploration |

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
- **Les tests doivent tourner dans les bibliothèques de la machine qui construit.** Les collecteurs ont été écrits
  et testés sous pandas 2 (horloges en nanosecondes), la machine de construction avait pandas 3 (microsecondes).
  Deux défauts silencieux en sont venus : `eia930_H` (lot b) lisait des microsecondes comme des nanosecondes et
  posait 69 000 heures sur 70 cases ; une ligne de la source néerlandaise datée de l'an 4202, que pandas 2 refuse
  et que pandas 3 lit, étirait les quatre séries de la gare de Rotterdam sur 797 506 jours. Trouvés le
  1er décembre par la lecture des longueurs médianes et des dates de fin de chaque sous-ensemble. Depuis :
  `build_corpus.sh` commence par les tests du dépôt dans l'environnement du build, l'empreinte note les versions
  de python, numpy et pandas, et aucune conversion d'horloge en entier ne suppose une unité.
- **Une date fausse dans une source étire une grille.** Tout collecteur qui pose des événements sur une grille
  doit borner les dates à la période de ses fichiers.
- **Une réponse sans longueur annoncée peut arriver coupée.** Deux portails publics ont rendu des tables coupées
  en pleine ligne, gardées comme entières ; `download` refuse désormais un flux qui s'arrête avant son dernier
  morceau. Les caches des 91 premiers collecteurs avaient déjà été supprimés et n'ont pas pu être revérifiés.
- **Un capteur en panne écrit n'importe quoi, et un code de valeur manquante ressemble à une mesure.** Le
  1er décembre, trois relevés sur toutes les racines ont trouvé dans dix sous-ensembles de ce lot des valeurs
  qu'aucun capteur ne donne : -999, -7999 et 99999 gardés comme des mesures (puits, parc solaire, météo horaire
  mondiale, qualité de l'air européenne, Météo-France), une température de fond à 1,7e38 °C (une fenêtre qui la
  contient déborde en float32), une pression à 1,02e7 hPa, un vent à 2 890 m/s, une humidité à 747 %. Là où le
  collecteur moyennait plusieurs lectures, le code faussait la moyenne sans y apparaître (une humidité horaire de
  -306 %). Règles retenues : un code ou une valeur hors de la plage de son unité devient un trou **avant** toute
  moyenne ; une plage se choisit large et se vérifie sur les données, parce qu'une source étiquette mal ses
  unités (kelvins ou degrés Fahrenheit sous « C », production comptée négative) et qu'une borne serrée coupe
  alors du vrai signal ; tout sous-ensemble reconstruit est comparé série par série à l'ancien avant de le
  remplacer. Avant de promouvoir un collecteur : `value_check.py`, `sentinel_check.py`, `range_check.py`,
  `span_check.py`, `stretch_check.py` (archivés avec les outils de la collecte).
