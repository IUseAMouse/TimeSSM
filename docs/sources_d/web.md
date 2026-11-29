# Famille `web` : `scripts/collect_web.py`

Neuf collecteurs, quinze sous-ensembles. « Mesuré » : le collecteur a tourné pour de vrai sur la source
entière. « Mesuré sur une partie » : le même code a tourné sur une partie de la source, dite à chaque fois,
et le total est extrapolé. « Estimé » : seules les fonctions de lecture ont tourné, sur un échantillon réel
de quelques Mo.

| Sous-ensemble | Cadence | Détenteur | Licence | Origine | Canaux et rôles | Transformations | Taille (séries, points) | Recoupements écartés |
|---|---|---|---|---|---|---|---|---|
| `wikipedia_articles_D` | 1 jour | Wikimedia Foundation | CC0 1.0 (« All Analytics datasets are available under the Creative Commons CC0 dedication », lu sur le readme des dumps) | `https://dumps.wikimedia.org/other/pageview_complete/monthly/AAAA/AAAA-MM/pageviews-AAAAMM-user.bz2`, les 16 fichiers de 2020-06 à 2021-09 (39,5 Go ; aucun autre fichier n'est lu) | `views` (rôle vide : série seule) | 19 éditions hors anglais (`ar de es fa fr he id it ja ko nl pl pt ru sv tr uk vi zh`). Candidats : titres ayant une ligne d'au moins 300 vues en juin 2020 par un seul mode d'accès, avec identifiant de page, sans deux-points (autres espaces de noms) et hors titre `-`. Tirage de 10 000 titres par édition (graine 20261129, liste triée). Vues quotidiennes sommées sur les modes d'accès (bureau, web mobile, application) et sur les identifiants de page d'un même titre. Un jour absent de la ligne vaut 0 vue (le dump ne nomme que les jours non nuls) ; un mois non téléchargé serait un trou (NaN). | Estimé : jusqu'à 190 000 séries de 487 jours, soit 92 M de points au plus | Aucun jeu de test. L'anglais est écarté (il est dans `wiki_daily_100k_D`) ; la fenêtre est postérieure à l'échantillon Kaggle (2015-07 à 2017-09) que portent `extended_web_traffic`, `kaggle_web_traffic_weekly` et `wiki-rolling_nips`. Recoupement toléré restant : `wikipedia_articles_W` (vues hebdomadaires 2016-2025 des articles les plus lus des mêmes éditions). |
| `wiki_daily_100k_D` | 1 jour | Wikimedia Foundation ; mise en forme Amazon (corpus Chronos) | CC0 (champ `license` de la configuration, et dédicace CC0 de Wikimedia) | Hugging Face `autogluon/chronos_datasets`, `wiki_daily_100k/train-0000{0..4}-of-00005.parquet` (0,59 Go) | `views` (rôle vide) | Une ligne du dépôt = une série ; remise sur un axe quotidien régulier d'après ses horodatages. Identifiant `en.wikipedia:<page_name>`. | Annoncé par le dépôt : 100 000 séries de 2 741 jours (2015-07-01 à 2022-12-31), 274 M de points. Non exécuté (0,59 Go). | Aucun jeu de test. Recoupement toléré : les articles anglais de l'échantillon Kaggle 2015-2017 (`extended_web_traffic`, `kaggle_web_traffic_weekly`, `wiki-rolling_nips`) et de `wikipedia_articles_W`. |
| `azure_vm_2019_5T` | 5 minutes | Microsoft | CC BY 4.0 (fichier LICENSE du dépôt `Azure/AzurePublicDataset`) | `https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/trace_data_vm_cpu_readings_vm_cpu_readings-file-{147..190}-of-195.csv.gz` (44 fichiers, 37,7 Go) | `cpu_min`, `cpu_avg`, `cpu_max` (%, rôles vides : trois lectures de la même grandeur) | Les 195 fichiers se suivent dans le temps (3,7 h chacun) : l'échantillon est une suite de 44 fichiers dont le premier est tiré (graine 20261129 : fichier 147). 20 000 machines tirées parmi celles présentes dans le premier fichier lu (liste triée). Grille de 5 minutes d'après l'horodatage relatif de la trace ; pas de date (`start` vide). Une machine sans lecture à un pas : NaN. | Estimé : 20 000 machines, 60 000 séries au plus, 1 960 pas au plus, soit 117 M de points au plus (moins : beaucoup de machines s'arrêtent avant la fin) | Aucun. `azure_vm_traces_2017` (base) est une autre trace (autre mois, autre flotte). Rien de Bitbrains ni de BOOM. |
| `ushcn_D` | 1 jour | CDIAC / ESS-DIVE (US DOE), stations NOAA ; mise en forme Amazon (corpus Chronos) | CC BY 4.0 (champ `license` du paquet ESS-DIVE `doi:10.3334/CDIAC/CLI.NDP019`, lu par l'API) | Hugging Face `autogluon/chronos_datasets`, `ushcn_daily/train-0000{0..2}-of-00003.parquet` (0,22 Go) | `precipitation`, `snowfall`, `snow_depth`, `temperature_max` (degF), `temperature_min` (degF) : cinq mesures conjointes d'une station, rôles vides | Une station = un item, identifiant `<État>_<coop_id sur 6 chiffres>` ; axe quotidien régulier, valeurs nulles du dépôt en NaN. Unités de précipitation et de neige laissées vides (non relues chez le détenteur). | Mesuré sur une partie (1 fichier sur 3) : 406 stations, 1 969 séries, 75,2 M de points. Extrapolé : 1 218 stations, environ 5 900 séries, 226 M de points. | Aucun jeu de test (`temperature_rain` est australien). À signaler : les stations USHCN font partie de GHCN-Daily, que la famille `earth` collecte (`ghcnd_D`) ; recoupement interne possible, non écarté ici. |
| `nrel_solar_5T` | 5 minutes | NREL, devenu NLR (US DOE) | Avis de données du site (`https://www.nlr.gov/disclaimer`) : « The user is granted the right, without any fee or cost, to use or copy the Data, provided that this entire notice appears in all copies of the Data », avec obligation de créditer DOE/NLR/Alliance | `https://www.nlr.gov/docs/libraries/grid/<code>-pv-2006.zip`, 50 archives d'État (1,96 Go), toutes celles de la page sauf `al` | `power` (MW, rôle vide) | Centrales simulées (année météo 2006), pas des mesures. Fichiers `Actual_*_5_Min.csv` remis sur la grille de 5 minutes de l'année (heure locale). Une centrale déjà lue dans une archive précédente est sautée : le Montana, le Nouveau-Mexique, le Dakota du Sud et le Texas ont une archive « est » et une archive « ouest » des mêmes centrales. | Mesuré sur une partie (2 archives sur 50 : `de`, `ri`) : 34 centrales, 3,57 M de points. Extrapolé au prorata des tailles d'archives : environ 4 950 centrales, 520 M de points. | **Alabama écarté** (archive `al-pv-2006.zip` jamais demandée) : ce sont les centrales de `solar` (GIFT-Eval) et de `solar` (fev-bench). Les configurations Chronos `solar` et `solar_1h` (mêmes centrales) ne sont pas collectées en plus. |
| `nrel_solar_H` | 1 heure | idem | idem | idem | `power` (MW, **target**), `day_ahead_forecast` (MW, **known**), `four_hour_ahead_forecast` (MW, rôle vide : connue 4 h à l'avance seulement) | Puissance horaire = moyenne des douze pas de 5 minutes de l'heure ; prévisions des fichiers `DA_*_60_Min.csv` et `HA4_*_60_Min.csv`. Une centrale sans fichier de prévision à J-1 est une erreur. | Mesuré sur la même partie : 34 centrales, 102 séries, 0,89 M de points. Extrapolé : environ 14 850 séries, 130 M de points. | idem |
| `cesnet_subnets_10T` | 10 minutes | CESNET (réseau tchèque de la recherche) | CC BY 4.0 (champ licence de l'enregistrement Zenodo 13382427) | `https://zenodo.org/api/records/13382427/files/institution_subnets.tar.gz/content` (0,77 Go), plus `times.tar.gz` et `weekends_and_holidays.csv` | Comptes `n_flows`, `n_packets`, `n_bytes`, `n_dest_asn`, `n_dest_ports`, `n_dest_ip` ; `tcp_udp_ratio_packets`, `tcp_udp_ratio_bytes`, `dir_ratio_packets`, `dir_ratio_bytes`, `avg_duration`, `avg_ttl` (rôles vides) ; `day_off` (**known** : week-ends et jours fériés du calendrier fourni) | Position de chaque fenêtre d'après son heure réelle (les identifiants de temps se suivent, pas les fenêtres : dix fenêtres sautées, dérive de quelques secondes). Du premier au dernier relevé de l'item : un compte vaut 0 sur une fenêtre couverte sans ligne (pas de trafic), les rapports et moyennes y restent NaN et ne sont gardés que si l'item a du trafic sur au moins la moitié de ses fenêtres. Une fenêtre sautée par la collecte est NaN partout. Écartés : un fichier de moins de 100 lignes, ou dont moins de 5 % des fenêtres (entre son premier et son dernier relevé) ont du trafic. | Estimé : 548 sous-réseaux au plus, 7 100 séries au plus, 287 M de points au plus | Aucun jeu de test. Les agrégats par institution (`cesnet_10T`, `cesnet_H`, déjà au corpus) sont des sommes de ces sous-réseaux : recoupement interne, signalé. |
| `cesnet_subnets_H` | 1 heure | idem | idem | idem (dossier `agg_1_hour`) | `n_flows`, `n_packets`, `n_bytes`, `sum_n_dest_*` (comptes) ; `average_n_dest_*`, `std_n_dest_*`, rapports, `avg_duration`, `avg_ttl` ; `day_off` (**known**) | Agrégats horaires de la source, mêmes règles. | Estimé : 548 sous-réseaux, 10 400 séries au plus, 70 M de points au plus | idem |
| `cesnet_ip_10T` | 10 minutes | idem | idem | `…/files/ip_addresses_sample.tar.gz/content` (0,17 Go) : les 1 000 adresses de l'échantillon publié | comme `cesnet_subnets_10T` | idem | Mesuré sur une partie (300 fichiers sur 1 000) : 121 adresses gardées, 1 129 séries, 42,5 M de points ; rapports et moyennes gardés pour 47 d'entre elles ; part médiane de zéros dans `n_flows` : 73 %. Extrapolé : environ 400 adresses, 3 800 séries, 140 M de points. | Aucun. |
| `cesnet_ip_H` | 1 heure | idem | idem | idem | comme `cesnet_subnets_H` | idem | Mesuré sur une partie (300 fichiers sur 1 000) : 133 adresses gardées, 1 663 séries, 9,7 M de points. Extrapolé : environ 440 adresses, 5 500 séries, 32 M de points. | Aucun. |
| `mlab_ndt_D` | 1 jour | Measurement Lab | CC0 1.0 (« released under CC0 1.0 Universal with no restrictions on use », page des données) | `https://statistics.measurementlab.net/v0/<continent>[/<pays>[/<région>]]/<année>/histogram_daily_stats.json`, années 2020 à 2024 (2 785 fichiers au plus, 6,5 Go au plus) | Par sens (`download_`, `upload_`) : `median`, `q25`, `q75`, `mean`, `log_mean` (Mbit/s), `min_rtt` (ms), `tests` (nombre de mesures) ; rôles vides | 7 continents, 250 pays, 300 régions tirées (graine 20261129, liste triée de toutes les régions). Une valeur par jour (les statistiques du jour sont répétées sur les 8 classes d'histogramme : on garde la première). Les niveaux ville et opérateur (`asn`) ne sont pas pris. | Estimé : 557 lieux, 7 800 séries au plus, 12 M de points au plus (1 547 jours du 2020-01-01 au 2024-03-26). Mesuré sur une partie (Antarctique seul, 2 régions) : 3 items, 40 séries. | Aucun. |
| `tor_users_D` | 1 jour | The Tor Project | CC0 (« Data on this site is freely available under a CC0 no copyright declaration », page des statistiques) | `https://metrics.torproject.org/userstats-relay-country.csv` et `userstats-bridge-country.csv`, `?start=2007-01-01&end=2026-10-31` | `relay_users`, `bridge_users` (estimations ; rôles vides) | Un pays = un item (`users:<code>` ; `users:all` pour le total, `users:??` pour l'origine inconnue). Bornes `lower`/`upper` et `frac` non prises. | **Mesuré** : 261 items, 516 séries, 2 755 745 points | Aucun. |
| `tor_network_D` | 1 jour | idem | idem | 27 tables `https://metrics.torproject.org/<table>.csv` (liste `TOR_TABLES`) | Colonnes de valeurs de chaque table (relais, ponts, bande passante, quartiles de performance, téléchargements…) ; rôles vides | Un item par combinaison des colonnes clés de la table (par exemple `torperf:51200:op-de8a:public`). | **Mesuré** : 715 items, 2 045 séries, 2 288 127 points | Aucun. |
| `steam_players_5T` | 5 minutes | D. Vihanga et al. (Mendeley Data `ycy3sy3vj2`), relevés de l'API Steamworks | CC BY 4.0 (champ licence de l'API Mendeley) | `PlayerCountHistoryPart1.zip` (0,81 Go) | `players` (rôle vide : série seule) | Les 1 000 jeux les plus joués ; grille de 5 minutes (UTC), un relevé est rangé dans le pas où il tombe. | Estimé : 1 000 séries de 280 224 pas, 280 M de points | Aucun. |
| `steam_H` | 1 heure | idem | idem | les trois fichiers : `PlayerCountHistoryPart1.zip`, `PlayerCountHistoryPart2.zip` (72 Mo), `PriceHistory.zip` (1,7 Mo) | `players` (**target**), `price` (USD, **known**), `discount` (%, **known**) | 2 000 jeux : moyenne horaire des relevés de 5 minutes pour les 1 000 premiers, relevés horaires natifs pour les 1 000 suivants. Prix final et remise du jour (historique quotidien, 2019-04-07 à 2020-08-12, 1 512 jeux payants) répétés sur les heures du jour UTC ; NaN avant le début de l'historique. Un historique de prix qui ne rencontre aucun jour des joueurs est une erreur. | Estimé : 2 000 items, 5 000 séries au plus, 82 M de points au plus | Aucun. |

Rôles laissés vides partout où la source ne désigne pas ce qu'on prévoit (mesures conjointes d'un même
objet). Les seuls « known » sont : la prévision à J-1 des centrales solaires, le calendrier des jours chômés
de CESNET, le prix et la remise des jeux Steam.

## Pièges d'acquisition

- **Wikimedia.** Le miroir limite à deux connexions par adresse : les seize fichiers sont pris l'un après
  l'autre. Un fichier mensuel fait 2,3 à 2,7 Go compressé, environ 15 Go et 250 millions de lignes une fois
  décompressé (dix minutes de décompression par fichier ; quatre fichiers sont lus de front). La colonne des
  jours est codée par lettres (`A` = le 1er … `Z` = le 26, puis `[ \ ] ^ _` pour 27 à 31) et ne nomme que les
  jours non nuls ; vérifié sur 200 000 lignes : la somme des jours redonne le total mensuel. Lignes sans
  identifiant de page (`null`), titre `-` portant des milliers d'identifiants, même titre sous plusieurs
  identifiants : tous traités. Les fichiers quotidiens (comptes horaires, 0,5 Go par jour) ne tiennent pas
  dans la règle de taille.
- **Azure 2019.** La fiche de recherche disait les lignes « sans ordre entre fichiers » ; l'échantillon réel
  montre le contraire : chaque fichier couvre 3,7 heures consécutives de toutes les machines (fichier 1 à
  t = 0, fichier 100 à t = 1 321 200 s, fichier 195 à t = 2 587 800 s). Un tirage de fichiers épars ne
  donnerait que des lambeaux : il faut des fichiers consécutifs. Pas de ligne d'en-tête, fins de ligne
  `\r\n`, dernier fichier partiel (0,24 Go), temps relatif au début de la trace.
- **NREL.** `www.nrel.gov` ne se résout plus : le laboratoire s'appelle NLR et le site est `www.nlr.gov` ;
  chaque archive répond par une redirection vers `/media/…?sfvrsn=…`. Les archives « est » et « ouest » du
  Montana, du Nouveau-Mexique, du Dakota du Sud et du Texas contiennent les mêmes centrales (prévisions
  identiques octet pour octet, puissance à 5 minutes d'un autre tirage, corrélée à 0,97) : sans
  dédoublonnage on stockerait deux fois les mêmes sites.
- **CESNET.** Les identifiants de temps à 10 minutes sont consécutifs alors que dix fenêtres manquent et que
  l'horloge dérive ; il faut `times.tar.gz`. Une fenêtre sans trafic n'a pas de ligne (sur 1,78 million de
  lignes lues, aucune n'a zéro flux) : sans la règle du zéro, la série médiane d'une adresse est vide à 90 %.
  Les adresses de l'échantillon sont très creuses : l'adresse médiane n'a de trafic que sur 2 % de ses
  fenêtres de 10 minutes, d'où le plancher de 5 %, qui en écarte six sur dix. Sur la machine locale (7 Go
  partagés avec d'autres collectes) un premier essai sur les 1 000 adresses, avant ce plancher, a été tué par
  le noyau faute de mémoire : les mesures portent sur 300 fichiers.
- **M-Lab.** L'API de statistiques s'arrête au 2024-03-26 (pas de fichier 2025). Chaque fichier lieu-année
  pèse 2,3 Mo pour 365 valeurs utiles par canal. La liste des lieux se lit par
  `https://statistics.measurementlab.net/?delimiter=/&prefix=…` (pages de 1 000, `marker`). Les archives
  brutes et BigQuery demandent un compte Google : non prises.
- **Tor.** `na` est la Namibie : la lecture désactive les valeurs manquantes par défaut de pandas. Le pays
  vide est le total. Les tables `hidserv-*` contiennent des valeurs négatives (statistiques bruitées à la
  source), gardées telles quelles.
- **Steam.** Les fichiers se demandent par identifiant de fichier Mendeley (`…/files/<uuid>/file_downloaded`),
  pas par nom.
- **Chronos.** Les configurations rangent une série par ligne (listes d'horodatages et de valeurs) ; les
  fichiers se prennent directement par leur chemin, sans la bibliothèque `datasets`.

## Non retenues

- **Telecom Italia, Milan et Trentin (ODbL)** : les tables d'activité (`doi:10.7910/DVN/EGZHFV`, `QLCABU`),
  la grille de Milan (`QJWLFU`) et les précipitations de Milan (`S2UGMD`) répondent HTTP 400 « You may not
  download this file without the required Guestbook response for guestbookID 96 ». Le livre d'or demande une
  identité : contraire à la règle (aucun nom ni courriel dans une requête). Seuls restent libres la météo et
  les précipitations du Trentin, les stations de Milan et la grille du Trentin : des covariables sans cible.
  Aucun miroir ouvert trouvé (Hugging Face, Zenodo). La fiche de recherche disait « API Dataverse, sans clé » :
  vrai pour la liste des fichiers, faux pour leur contenu.
- **`mexico_city_bikes` (Chronos)** : licence d'origine illisible. `ecobici.cdmx.gob.mx` refuse la
  connexion depuis cette machine, `datos.cdmx.gob.mx` ne répond pas, et le champ `license` de la
  configuration est vide.
- **Configurations Chronos `solar` et `solar_1h`** : remplacées par les fichiers d'origine, qui portent en
  plus les prévisions de chaque centrale.
- **CESNET-TimeSeries24, jeu complet des adresses** (`ip_addresses_full.tar.gz`, 40,05 Go, 275 000 adresses) :
  40 Go pour un seul fichier, à la limite de la règle de taille, et des adresses en majorité presque
  vides (six sur dix de l'échantillon publié tombent sous le plancher d'activité). L'échantillon de 1 000
  adresses du même enregistrement est pris à la place ; le jeu complet reste possible avec un tirage. Les
  agrégats journaliers (`agg_1_day`, 280 points par série) se déduisent des horaires.
- **ClusterWise et télémétrie de Summit** : l'origine (OLCF, `doi:10.13139/OLCF/1861393`) fait 643 Go, se
  télécharge par Globus et n'affiche pas de licence sur sa page ; ClusterWise
  (`MachaParfait/ClusterWise`, 221 Go, 144 fichiers de 1,5 Go) est une remise en forme par un tiers,
  étiquetée CC BY 4.0 sans que l'origine le dise. Licence pas assez claire.
- **Traces IBM Cloud Code Engine (MIT)** : fichiers `pickle` (leur lecture exécute du code), 6 Go de dépôt
  git pour 52 Go décompressés, journaux de requêtes à agréger.
- **Traces Alibaba (microservices, GPU)** : pas de fichier de licence, seulement « for research or study
  purpose ».
- **Tor, table `userstats-bridge-combined`** : 870 lignes par jour, redondante avec les tables par pays et
  par transport.
- **Exclusions obligatoires, rien de collecté** : Datadog BOOM, Amazon Redset, Bitbrains, BizITObs, M4, M5 et
  compétitions Kaggle de vente, `training_corpus_tsmixup_10m`, `dominick`, centrales solaires d'Alabama.
