# Reconstruire le corpus

Les données du corpus ne sont conservées nulle part : elles sont reconstruites sur chaque nouvelle machine.
Ce qui reste d'une machine à l'autre, c'est ce dépôt (les collecteurs, les générateurs, les règles d'exclusion)
et l'empreinte du dernier corpus construit, dans `docs/corpus/`.

## Une commande

    DATA=/workspace/data bash scripts/build_corpus.sh

Le script enchaîne onze étapes. Chacune laisse un marqueur dans `$DATA/build_logs/` : relancer la commande
reprend là où elle s'était arrêtée. Avant la première, il vérifie ce dont les étapes ont besoin sur la machine et
s'arrête en le nommant s'il manque quelque chose : les modules Python `numpy`, `pandas`, `pyarrow`, `scipy`,
`h5py`, `datasets`, `huggingface_hub`, `torch`, `pytest`, et les outils `git`, `tar`, `unrar`, `unzip`.

| Étape | Ce qu'elle fait | Sortie |
|---|---|---|
| `tests` | les tests du dépôt dans les bibliothèques de la machine : un collecteur écrit sous un pandas et lancé sous un autre a déjà rempli un sous-ensemble de travers sans lever d'erreur | |
| `base` | télécharge et convertit `Salesforce/GiftEvalPretrain`, avec les fichiers d'identité des séries | `$DATA/base` |
| `ext_a` | sources collectées, premier lot (`fetch_sources.py`, [DATA.md](DATA.md)) | `$DATA/ext_a` |
| `ext_b` | deuxième lot (`fetch_sources_b.py`, [DATA_b.md](DATA_b.md)) | `$DATA/ext_b` |
| `ext_c` | troisième lot (`fetch_sources_c.py`, [DATA_c.md](DATA_c.md)) | `$DATA/ext_c` |
| `ext_d` | quatrième lot, gardé en items avec noms, unités et rôles (`fetch_sources_d.py`, [DATA_d.md](DATA_d.md)) : les collecteurs de `scripts/collect_validated.txt` | `$DATA/ext_d` |
| `synthetic` | les familles synthétiques, à graine fixe : trois de séries seules, cinq d'items à rôles | `$DATA/syn_v4`, `syn_template`, `syn_v8`, `syn_items` |
| `references` | GIFT-Eval et les séries de fev-bench, sur lesquelles rien ne doit être entraîné | `$DATA/gift_eval`, `$DATA/fev_series` |
| `audit` | chaque racine réelle contre chaque référence, par valeur, à 5 fenêtres alignées | `$DATA/audit/*_verified_5.json` |
| `merge` | toutes les racines réunies, sans les séries signalées, sans `weather` ni `wdi_A` | `$OUT` (défaut `$DATA/corpus`) |
| `fingerprint` | comptes et SHA-256 par sous-ensemble, comparés à `$EXPECT` s'il est donné | `$OUT/fingerprint.json` |

Un collecteur qui échoue sur une source écrit `FAILED` et continue. Le script s'arrête alors à la fin de l'étape,
nomme les sources en échec et ne pose pas de marqueur : on relance (les téléchargements sont en cache), ou on
accepte un corpus sans elles avec `ALLOW_FAILED=1`. Variables utiles : `STEPS` (un sous-ensemble des étapes),
`BASE` (une conversion de GiftEvalPretrain déjà faite), `JEPA` (le dépôt d'évaluation, pour l'export de fev-bench),
`PY`, `WORKERS`.

La commande donne le contenu du corpus v14. Les corpus v15 à v17, que lisent les derniers entraînements, s'en
déduisent par les étapes de la section [De v14 à v17](#de-v14-à-v17).

## Le quatrième lot

Le quatrième lot compte plus de cent collecteurs en dix familles. L'étape `ext_d` n'exécute que ceux de
`scripts/collect_validated.txt` : un collecteur y entre après une exécution complète lue et auditée, selon la
procédure de [DATA_d.md](DATA_d.md). Une reconstruction ne dépend donc jamais d'un collecteur que personne n'a vu
finir. Pour collecter aussi les autres : `python scripts/fetch_sources_d.py --all --raw $DATA/raw_d2 --out
$DATA/ext_d_stage`, dans un dossier d'attente.

À la clôture du 1er décembre 2026 : 106 collecteurs validés, 195 sous-ensembles, 22.2 milliards de points.
Mesuré à la première collecte (29 et 30 novembre 2026, 91 collecteurs) : 505 Go de téléchargements sous
`$DATA/raw_d2`, 77 Go une fois convertis (161 sous-ensembles, 20.3 milliards de points), une vingtaine d'heures
pour les sources les plus lentes (hydrologie, API à débit limité), les familles lancées en parallèle. Sur un
disque de 1 To le cache brut ne tient pas avec le reste : il est supprimé source par source une fois le
sous-ensemble écrit, lu et audité (`$DATA/raw_d2/<source>`), et une reconstruction le retélécharge.

## Les données synthétiques

Trois familles de séries seules et cinq familles d'items, toutes reconstruites à l'identique (graines fixes), un sous-ensemble par cadence et par générateur :

| Famille | Script | Contenu | Séries | Points |
|---|---|---|---|---|
| v4 | `build_synthetic_v4.py` | sommes de cycles, bruit lisse, séries en rafales et intermittentes | 774 000 | 2.05 milliards |
| formes répétées | `build_synthetic_template.py` | profils à angles répétés (palier de semaine, heure de pointe), tendance, saut de niveau | 193 500 | 0.51 milliard |
| v8 | `build_synthetic_v8.py` | ARIMA avec GARCH et terme saisonnier, régimes de Markov, calendrier, croissance | 583 500 | 1.51 milliard |
| items : `items` | `build_synthetic_items.py` | cibles qui écoutent des pilotes (retard, mémoire, réponse, gain), canaux qui répondent | 211 043 (32 250 items) | 0.56 milliard |
| items : `mixed` | idem | lignes qui sont des mélanges de sources cachées, chacune lue à son retard et par sa réponse ; dérive commune ; ligne somme | 187 929 (32 250 items) | 0.49 milliard |
| items : `graph` | idem | causes en chaîne : chaque ligne écoute des lignes antérieures (médiateur, cause commune) et a peu de vie propre | 206 192 (32 250 items) | 0.55 milliard |
| items : `state` | idem | grandeurs qui accumulent ce qu'on leur fait : pièce chauffée, cuve, stock à délai de livraison, file d'attente, objet poussé entre des murs, système linéaire à entrées | 129 158 (32 250 items) | 0.34 milliard |
| items : `counts` | idem | comptages dont le taux est multiplié par ce qui est connu d'avance : prix, promotion et creux qui la suit, jour récurrent préparé, fermeture, réponse en V à une météo, plafond | 215 135 (32 250 items) | 0.57 milliard |

Les items synthétiques font 2.52 milliards de points (60 sous-ensembles `synth_<famille>_<cadence>`, 161 250 items).
Chaque famille lie ses lignes d'une façon qui lui est propre : c'est la variété des mécanismes qui est cherchée,
pas le volume. Un entraînement en tire la part fixée par `data.p_synth_items` (0.4 dans `configs/patched/trunk.yaml`),
à égalité entre familles ; sans ce réglage elles sont tirées avec les sources réelles, selon leur taille.

Dans la famille `items`, un item est fait de pilotes (une série des familles ci-dessus, connue d'avance ou seulement jusqu'à
maintenant ; un train d'impulsions comme une promotion, connu ; un réglage tenu entre deux changements, une
action), d'une à quatre cibles qui écoutent chacune une partie des pilotes (retard, mémoire éventuelle, une
réponse parmi quatre : linéaire, saturée, à seuil, multiplicative ; un gain propre ; ou aucun effet), d'un facteur
caché que plusieurs cibles peuvent partager, et de canaux qui répondent à une cible, aussitôt ou avec mémoire.
Les rôles sont écrits avec les séries, comme pour les sources collectées.

Les quatre autres familles :

- **`mixed`** : une à quatre sources cachées (une sur quatre est une dérive cumulée) ; chaque ligne mélange une à
  trois sources, chacune à un retard tiré dans la même loi que ci-dessous et par une réponse parmi cinq (linéaire,
  saturée, redressée, valeur absolue, carré), plus une série propre qui fait de 0 à 90 % de sa variance. Aucune
  ligne n'est un pilote par nature : les rôles sont tirés (cible 60 %, connue d'avance 20 %, passée 20 %).
- **`graph`** : une à plusieurs racines (les pilotes de la famille `items`), puis des nœuds qui écoutent un à
  trois nœuds antérieurs. Sept nœuds sur dix n'ont presque pas de vie propre (bruit blanc, gain de 3 à 10).
  Le dernier nœud est une cible ; les autres le sont à 70 %, sinon ce sont des mesures passées.
- **`state`** : six petits mondes simulés pas à pas, à paramètres tirés. La consigne suit un plan indépendant de
  la grandeur (une intervention) ou une règle qui la regarde (thermostat, maintien de niveau, réapprovisionnement
  au seuil, effectif ajusté à la file, poursuite d'un but), une fois sur deux. Les réglages sont des actions ;
  les consignes et les buts sont connus d'avance. Dans le stock régulé, les livraisons sont une mesure passée et
  non une ligne connue d'avance : elles découlent des commandes futures, donc du stock futur.
- **`counts`** : une à quatre cibles (ventes) partagent des jours récurrents, une fermeture et une météo ; chacune
  a son prix et ses promotions. L'effet d'un jour récurrent peut commencer jusqu'à sept pas avant lui : c'est le
  seul cas où une covariable connue d'avance agit avant sa date.

Loi des liens par famille (`lag_law.py`, 24 items par sous-ensemble ; lien = corrélation absolue ≥ 0.3 entre
une cible et le canal, au meilleur décalage) :

| Famille, rôle du canal | Paires liées | Parmi elles : au même pas | Cible en retard de deux pas ou plus | Cible en avance de deux pas ou plus |
|---|---|---|---|---|
| `items`, connu d'avance | 27 % | 35 % | 34 % | 18 % |
| `items`, réglage | 40 % | 11 % | 65 % | 15 % |
| `mixed`, connu d'avance | 40 % | 29 % | 28 % | 35 % |
| `graph`, connu d'avance | 34 % | 49 % | 25 % | 3 % |
| `graph`, réglage | 38 % | 49 % | 30 % | 5 % |
| `state`, connu d'avance | 55 % | 18 % | 63 % | 4 % |
| `state`, réglage | 51 % | 6 % | 60 % | 26 % |
| `counts`, connu d'avance | 25 % | 92 % | 2 % | 4 % |

Seule la famille `items` a été réglée sur le réel ; les autres reprennent sa loi de retards sans réglage propre.
Les réglages de `state` en avance sur la cible (26 %) sont ceux des mondes régulés, où la consigne suit la grandeur.

Pour la famille `items`, les retards et la force des effets sont réglés sur les items réels du quatrième lot, mesurés item par item par
`scripts/audit_alignment.py` (décalage du meilleur accord entre une cible et un canal, cycle journalier retiré) :

| Covariables connues d'avance | Items réels (5 003 paires) | Items synthétiques (756 paires) |
|---|---|---|
| corrélation absolue : quartile bas, médiane, quartile haut, neuvième décile | 0.11, 0.25, 0.44, 0.68 | 0.05, 0.13, 0.32, 0.58 |
| paires liées (corrélation ≥ 0.3) | 42 % | 27 % |
| parmi elles, à moins d'un pas | 55 % | 48 % |
| parmi elles, cible en retard de deux pas ou plus | 27 % | 34 % |
| parmi elles, cible en avance de deux pas ou plus | 19 % | 18 % |

Les retards sont proches du réel ; les liens synthétiques restent plus faibles au sens de cette mesure, qui est
linéaire, alors qu'une partie des réponses synthétiques ne l'est pas. Le générateur d'avant (items fabriqués à
la volée pendant l'entraînement) retardait l'effet de 0 à 24 pas à parts égales, soit 4 % d'effets au même pas.

## De v14 à v17

Les corpus v15 à v17 ajoutent à v14 les jeux de fev-bench stockés à d'autres pas que ceux de ses tâches
(sous-ensembles `fevr_*`, `scripts/build_fev_resampled.py`), sous la règle du 8 décembre 2026 : fev-bench compte
un jeu comme vu à l'entraînement s'il l'a été à la fréquence d'une de ses tâches ; GIFT-Eval ne tranche pas, et
ses dix sources communes sont coupées avant le premier instant qu'il note. Ces étapes ne sont pas dans
`build_corpus.sh` : elles se lancent à la main, dans l'ordre, avec `PYTHONPATH=src:scripts:<dépôt
d'évaluation>/src` et `D` la racine des données. Ce sont les commandes qui ont tourné, aux chemins près.

Chaque ajout est audité deux fois par valeurs contre `$D/gift_eval` et `$D/fev_series` (étape `references`) : ses
séries stockées, puis les lectures qu'en fait l'échantillonneur (moyennes par blocs, à chaque facteur et à
chaque phase), écrites comme une racine sur laquelle rien n'est entraîné. L'audit est toujours la même commande,
notée `audit <référence> <racine>` plus bas :

    python scripts/audit_overlap.py --gift $D/<référence> --corpus $D/<racine> --verify --all --min-aligned 5 \
        --out <dossier de rapports>/<nom>.json

Elle écrit `<nom>_verified_5.json`, la liste des séries à écarter que `merge_corpus.py --drop` applique.

**Une fois : les jeux tels quels, pour l'audit seulement.**

    python scripts/build_fev_resampled.py $D/audit_fev_native --native
    audit gift_eval audit_fev_native        # -> $D/audit_fev_native_out/fev_native_gift_eval_verified_5.json

Hors des dix sources communes par le nom, l'audit signale des séries de cinq sources (`fred_md_2025`,
`fred_qd_2025`, `us_consumption` : des copies de M4 ; `world_life_expectancy`, `solar_with_weather` : des accords
courts). Le constructeur les écarte quand il reçoit ce rapport : `DROP="--drop $D/audit_fev_native
$D/audit_fev_native_out/fev_native_gift_eval_verified_5.json"`.

**v15 : la famille entière, hors des dix sources communes (48 sous-ensembles).**

    python scripts/build_fev_resampled.py $D/ext_fev_b $DROP
    python scripts/fev_readings.py $D/ext_fev_b $D/audit_fev_readings_b $D/audit_fev_native fevn_epf_np fevn_ETT_15T
    audit {fev_series,gift_eval} ext_fev_b              # -> $D/audit_ext_fev_b_out/
    audit {fev_series,gift_eval} audit_fev_readings_b   # -> $D/audit_fev_readings_b_out/
    python scripts/readings_drops.py $D/audit_fev_readings_b $D/audit_v15_b/family_readings_verified_5.json \
        --reports $D/audit_fev_readings_b_out/*_verified_5.json

Les deux noms donnés à `fev_readings.py` sont des contrôles : deux jeux tels quels, que l'audit doit signaler.
Le même audit par lectures est ensuite fait sur le corpus lui-même, parce qu'une série mensuelle de FRED lue par
moyennes sur un an redonnait une série de `m4_yearly` : les sous-ensembles réels mensuels et trimestriels, lus au
trimestre et à l'année.

    python scripts/corpus_readings.py $D/<corpus v14 et la famille> $D/audit_low_readings 16
    audit {gift_eval,fev_series} audit_low_readings     # -> $D/audit_low_readings_out/
    python scripts/readings_drops.py $D/audit_low_readings $D/audit_v15_b/low_readings_verified_5.json \
        --reports $D/audit_low_readings_out/*_verified_5.json --merged $D/<ce corpus> \
        --roots <les racines réelles de la fusion> --dropped <les rapports déjà appliqués à cette fusion>

    python scripts/merge_corpus.py --out $D/corpus_v15 --drop <chaque rapport, un --drop par fichier> \
        $D/v11_base $D/ext_a $D/ext_b $D/ext_c $D/ext_d $D/ext_e_stage \
        $D/syn_v4 $D/syn_template $D/syn_v8 $D/syn_items_v14 $D/ext_fev_b --drop-subset weather wdi_A

Les rapports appliqués : ceux de v14 (`$D/audit/*_verified_5.json`, et ceux de BOOM), ceux de la famille
(`audit_ext_fev_b_out`), les deux de `audit_v15_b`, et la série 1274 de `eia930_H` (l'échange du réseau du Texas,
que le collecteur écarte lui-même depuis le 8 décembre). Sur la machine d'origine BOOM avait été collecté à part
(`ext_e_stage`) et les items synthétiques réécrits (`syn_items_v14`) ; une reconstruction les trouve dans `ext_d`
et `syn_items`. Contre v14 : 48 sous-ensembles de plus, 608 séries de moins dans onze sous-ensembles (607 dont
une lecture redonnait une série de GIFT-Eval ou de fev-bench, et l'échange du Texas).

**v16 : les dix sources communes à GIFT-Eval, coupées avant ce qu'il note (10 sous-ensembles).**

    TEN=ETT,LOOP_SEATTLE,M_DENSE,SZ_TAXI,bizitobs_l2c,hierarchical_sales,hospital,jena_weather,restaurant,solar
    python scripts/gift_tails.py $D/gift_eval $D/gift_tails ett1 ett2 loop_seattle m_dense sz_taxi bizitobs_l2c \
        hierarchical_sales hospital jena_weather restaurant solar
    python scripts/build_fev_resampled.py $D/audit_fev_native_g --native --gift $D/gift_eval --only $TEN
    python scripts/build_fev_resampled.py $D/ext_fev_g --gift $D/gift_eval --only $TEN
    python scripts/fev_readings.py $D/ext_fev_g $D/audit_fev_readings_g $D/audit_fev_native fevn_epf_np fevn_ETT_15T
    audit gift_tails audit_fev_native_g                 # rien ne doit être signalé
    audit gift_tails audit_fev_native                   # contrôle : doit être signalé
    audit {gift_eval,fev_series} ext_fev_g
    audit {gift_eval,fev_series} audit_fev_readings_g
    python scripts/readings_drops.py $D/audit_fev_readings_g $D/audit_v16/family_readings_verified_5.json \
        --reports <les deux rapports des lectures>
    python scripts/merge_corpus.py --out $D/corpus_v16 --drop <les rapports des séries stockées et celui des lectures> \
        $D/corpus_v15 $D/ext_fev_g

`gift_tails` ne contient que les pas que GIFT-Eval note : c'est la référence qui prouve la coupe. Les trois
sous-ensembles du dev que l'audit contre fev-bench avait vidés (`gfc14_load`, `gfc17_load`, `kdd2022`, zéro série)
sortent de l'empreinte, la fusion lisant v15 comme une racine.

**v17 : une seconde variante de chaque source, à la moitié d'un nombre impair du pas le plus fin de ses tâches
(49 sous-ensembles).**

    python scripts/build_fev_resampled.py $D/ext_fev_h --half --gift $D/gift_eval --only $TEN
    python scripts/build_fev_resampled.py $D/ext_fev_h --half $DROP
    python scripts/fev_leak_check.py $D/ext_fev_h docs/corpus/bench_sources.csv
    python scripts/ends_check_h.py $D/ext_fev_h $D/ext_fev_g $D/gift_eval
    python scripts/fev_readings.py $D/ext_fev_h $D/audit_fev_readings_h $D/audit_fev_native fevn_epf_np fevn_ETT_15T
    audit {fev_series,gift_eval} ext_fev_h
    audit {fev_series,gift_eval} audit_fev_readings_h
    python scripts/readings_drops.py $D/audit_fev_readings_h $D/audit_v17/family_readings_verified_5.json \
        --reports <les deux rapports des lectures>
    python scripts/merge_corpus.py --out $D/corpus_v17 --drop <les rapports des séries stockées et celui des lectures> \
        $D/corpus_v16 $D/ext_fev_h
    python scripts/fev_leak_check.py $D/corpus_v17 docs/corpus/bench_sources.csv <config de l'entraînement> 3000

`fev_leak_check.py` vérifie par structure, puis à travers l'échantillonneur de la recette (3 000 batchs), qu'aucune
lecture de la famille ne tombe au pas d'une tâche ou d'une config de sa source ; `docs/corpus/bench_sources.csv`
donne ces pas (les 100 tâches de fev-bench, et les 24 pas des configs de GIFT-Eval sur les dix sources communes).
`ends_check_h.py` vérifie que les variantes des dix sources communes finissent avant le premier instant noté.

Après chaque fusion : `python scripts/corpus_fingerprint.py write --corpus $D/corpus_vNN --out
$D/corpus_vNN/fingerprint.json`, puis `compare` avec l'empreinte de `docs/corpus/`.

## Ce qu'une reconstruction garantit

- **Identique d'une fois sur l'autre :** la base (jeu public et versionné) et les familles synthétiques (graines fixes).
- **Proche, pas identique :** les sources vivantes. Les offices statistiques, les stations de rivière, de météo et
  de qualité de l'air révisent et prolongent leurs données ; les tirages de stations sont à graine fixe, mais sur
  la liste que la source publie ce jour-là.
- **Vérifiable :** `scripts/corpus_fingerprint.py compare ancienne.json nouvelle.json` dit quels sous-ensembles
  sont identiques, lesquels ont changé (et de combien de séries et de points), lesquels manquent. L'empreinte d'un
  corpus qui a servi à un entraînement est versionnée dans `docs/corpus/` ; elle note les versions de python, numpy
  et pandas de la machine qui l'a écrite.
- **Dépendant des bibliothèques, si l'on n'y prend garde :** pandas 3 garde ses horloges en microsecondes et lit
  des dates que pandas 2 refusait. Deux sous-ensembles en sont sortis faux sans erreur le 1er décembre 2026
  (`eia930_H`, `rail_nl_rdt_D`), d'où l'étape `tests`. Les collecteurs ne supposent plus d'unité d'horloge.

| Empreinte | Corpus | Entraînements qui l'ont lu |
|---|---|---|
| `docs/corpus/v11.fingerprint.json` | v11 : la base seule, 151 sous-ensembles, 1 243 558 séries, 8.08 milliards de points | `graft_s1`, `graft_u1` |
| `docs/corpus/v12.fingerprint.json` | v12 : la recette du modèle publié reconstruite (base, lots a à c, synthétique), 317 sous-ensembles, 15.77 milliards de points ; `eia930_H` y est faux | aucun |
| `docs/corpus/v13.fingerprint.json` | v13 : base, lots a à d, synthétique en séries et en items ; 572 sous-ensembles, 13 200 121 séries, 40.54 milliards de points (manifeste : `v13.manifest.json`) ; écrit sous python 3.12.3, numpy 2.5.5, pandas 3.1.1 | `trunk_v13` |
| `docs/corpus/v14.fingerprint.json` | v14 : v13 et BOOM (six sous-ensembles `boom_*`) ; les valeurs des 572 autres sont identiques, douze sous-ensembles d'items synthétiques changent de rôles ; 578 sous-ensembles, 13 250 814 séries, 40.71 milliards de points | `trunk_32k`, `trunk_3` à `trunk_8` |
| `docs/corpus/v15.fingerprint.json` | v15 : v14 et la famille `fevr_*` (48 sous-ensembles), sans 608 séries ; 626 sous-ensembles, 13 630 411 séries, 40.99 milliards de points | `trunk_9` |
| `docs/corpus/v16.fingerprint.json` | v16 : v15 et les dix sources communes à GIFT-Eval, coupées ; 633 sous-ensembles, 13 632 780 séries, 41.00 milliards de points | `trunk_10` |
| `docs/corpus/v17.fingerprint.json` | v17 : v16 et les variantes à demi-pas (49 sous-ensembles) ; 682 sous-ensembles, 14 013 569 séries, 41.35 milliards de points | `trunk_11`, `deep_24` |

Chaque empreinte de v13 à v17 a son manifeste (`vNN.manifest.json`), écrit sous les mêmes versions.

## Les règles d'exclusion

- Toute série qui partage 5 fenêtres alignées avec un jeu de GIFT-Eval (les 28, y compris ceux rangés par
  fréquence) ou avec une série de fev-bench est retirée. À ce seuil, quelques coïncidences sont retirées aussi
  (séries quantifiées) : c'est voulu. Une fenêtre dont les valeurs sont sur une droite n'est pas comparée : deux
  rampes ont toujours les mêmes rapports de croissance (une température qui monte d'un dixième par pas contre un
  tronçon interpolé d'un jeu de test). Avant cette règle, 46 % des séries d'une archive météo à 10 minutes étaient
  signalées à tort ; avec elle, les copies connues du lot b sont toutes retrouvées (15 sur 15 pour `walmart`,
  39 et 54 sur 39 et 54 pour les indicateurs de la Banque mondiale).
- Une lecture de l'échantillonneur compte comme une série : les moyennes par blocs d'une série, à chaque facteur
  et à chaque phase, sont auditées de la même façon quand elles tombent sur une cadence d'un banc (section
  [De v14 à v17](#de-v14-à-v17)). L'infra-horaire des sources collectées n'est pas couvert.
- Les listes de séries écartées sont versionnées dans `docs/corpus/exclusions/` : la base, BOOM (les jumeaux
  de ses jeux tenus à l'écart et les deux rapports d'audit), puis v15, v16 et v17 sous le nom du dossier de
  rapports d'où elles viennent. Un indice y est celui de la série dans son sous-ensemble tel qu'il a été collecté
  ce jour-là : après une nouvelle collecte, l'audit se refait, la liste ne se réapplique pas.
- `weather` est retiré en entier (ses stations sont dans `temperature_rain_with_missing`), `wdi_A` aussi
  (doublon de `worldbank_wdi_a`).
- Dans v13, l'audit contre fev-bench vide trois sous-ensembles du dev (`gfc14_load`, `gfc17_load`, `kdd2022`) et
  en entame quatre (`m5`, `fred_md`, `gfc12_load`, `favorita_transactions`) : ce sont des données de test de
  fev-bench. Le score du dev se lit donc dans le corpus des contrôles (`data.dev_root`, v11), pas dans v13, où il
  ne porterait plus que sur onze sous-ensembles sans le dire. **Le dev regarde des séries de fev-bench** : il
  sert à suivre un run, pas à choisir un modèle.
- Les sous-ensembles du dev (`DEV_SUBSETS`, `DEV_MULTI`, `DEV_ITEMS` dans `src/timessm/corpus.py`) restent dans le
  corpus et sont tenus hors de l'entraînement par leur nom, sauf `DEV_ITEMS`, qu'un contrôle laisse de côté et qu'un
  run final lit aussi (`data.train_on_dev_items`). `DEV_ITEMS` : dix sources entières du quatrième lot,
  à rôles déclarés, une ou deux par domaine (recharge, bâtiments, renouvelables, vente, hôpital, hydrologie, vélos,
  glycémie, et les deux souffleries à interventions réelles), environ 90 millions de points.

## Les corpus passés

Le script construit la réunion de tout ce qui a été collecté. Les versions passées en sont des étapes :

| Corpus | Contenu | Taille relevée à l'époque |
|---|---|---|
| v5 | base + lots a et b + synthétique v4 | |
| v6 | v5 sans les séries signalées, sans `weather` ni `wdi_A` | 196 sous-ensembles |
| v7 | v6 + la famille de formes répétées (12 sous-ensembles, 0.51 milliard de points) | 243 sous-ensembles, 11.70 milliards |
| v8 | v7 + synthétique v8 (1.51 milliard) : le corpus de TimeSSM-10M | 13.3 milliards |
| v9 | v8 + lot c (Eurostat, USGS, ISD, EPA) | 302 sous-ensembles, 14.9 milliards |
| v10 | v9 + second tirage du lot c (NDBC, ISD, USGS) | 316 sous-ensembles, 16.0 milliards |
| v11 | la base seule, avec fichiers d'identité (greffe de covariables) | 151 sous-ensembles, 8.08 milliards |

Le passage de 196 à 243 sous-ensembles entre v6 et v7 n'est documenté que par ses totaux. `STEPS` sans `ext_c`
donne la recette de v8. Aucune empreinte de v6 à v10 n'a été conservée : une reconstruction ne peut pas être
comparée à l'original, seulement à ces totaux. Les règles d'exclusion d'aujourd'hui sont plus larges que celles
de l'époque (14 jeux de GIFT-Eval n'étaient pas audités par valeur, fev-bench ne l'était pas du tout).

## Ce que la première exécution réelle a appris (29 novembre 2026)

- `noaa_water` : une année sans données revient en une ligne de texte ; sous pandas 3 elle changeait les dates de
  la station en chaînes et arrêtait le collecteur à la septième station. Corrigé.
- `epa` : une archive coupée par le serveur prenait son nom définitif et bloquait les trois sous-ensembles. Un
  téléchargement est maintenant entier ou absent (taille annoncée vérifiée, nouvel essai), et une archive tronquée
  par une exécution antérieure est mise de côté (`.bad`) puis redemandée.
- `usgs_streamflow` : une station par minute, 300 stations ; le service peut se taire une demi-heure. Chaque
  requête est abandonnée après trois minutes et tentée deux fois ; au-delà d'un cinquième de stations manquées le
  sous-ensemble n'est pas écrit, et une relance ne redemande que ce qui manque.
- `bosch` demande `h5py`, absent de la machine : d'où la vérification préalable ci-dessus.
- Durée : le lot a prend environ sept heures, presque toutes dans `usgs_streamflow`.

## Ce qui manque encore

- Les collecteurs des lots a, b et c n'écrivent pas de fichier d'identité : leurs séries n'ont ni date de début,
  ni nom de station, ni unité, et leurs items multivariés (stations météo, bouées, turbines) ne sont pas décrits.
  La base et le quatrième lot, eux, les ont.
- `eia930_H` (lot b) contenait la demande horaire des zones du réseau du Texas, la grandeur que notent quatre
  tâches de fev-bench ; le collecteur l'écarte depuis le 29 novembre 2026. Les corpus v8 à v11 la contenaient.
  Dans v12 ce sous-ensemble est faux (70 points par série, voir ci-dessus) : v12 n'a servi à aucun entraînement.
- La base n'a pas d'étiquette de domaine dans son manifeste.
- 36 séries de `china_air_quality` (base) font 397 335 pas pour 0,6 % de points observés : elles viennent telles
  quelles de GiftEvalPretrain. Mesuré sur le tirage d'un entraînement : moins de 1 % des lignes d'un batch n'ont
  aucun point observé, toutes sources confondues.
- Neuf collecteurs du quatrième lot ne sont pas dans la liste validée (état et raisons dans DATA_d.md).
- `build_corpus.sh` n'a pas été relancé en entier depuis v13 : BOOM est entré par un dossier d'attente, et les
  étapes de v15 à v17 ne sont écrites que dans ce document. Les outils de ces étapes (`fev_readings.py`,
  `corpus_readings.py`, `readings_drops.py`, `fev_leak_check.py`, `gift_tails.py`, `ends_check_h.py`) sont entrés
  dans le dépôt le 12 décembre 2026, tels qu'ils ont tourné, sans tests.
- Les rapports d'audit des lots a à d (les 21 917 séries écartées de v13) ne sont pas dans
  `docs/corpus/exclusions/` : ils n'existent que sur la machine de la collecte.
