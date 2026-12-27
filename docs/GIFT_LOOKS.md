# Regards sur GIFT-Eval

Les hypothèses et les réglages se choisissent sur `dev_eval.py`. Une seule décision s'est appuyée sur
GIFT-Eval : la durée du plateau de TimeSSM-10M, prolongé puis arrêté au vu de sa pente (regards 8 et 9).
Chaque évaluation est consignée ici, avec ce qu'elle a servi à décider.

| # | Date | Run | Réglage | CRPS | MASE | Usage |
|---|---|---|---|---|---|---|
| 1 | 2026-11-03 | base0 (20 000 pas, batch 256, corpus v5) | `+freq_delta`, sans flip | 0.5462 | 0.7834 | calibrer l'ambition ; aucune hypothèse choisie dessus |
| 2 | 2026-11-05 | causal0 (perte de contexte, `p_full` 0.5, 20 000 pas, v5) | `+freq_delta`, sans flip | 0.5233 | 0.7534 | mesurer le transfert du dev vers GIFT ; aucune hypothèse choisie dessus |
| 3 | 2026-11-05 | long0 (recette de causal0, corpus v7, 40 000 pas) | `+freq_delta`, sans flip | 0.5036 | 0.7290 | mesurer le gain de la durée et de v7 sur GIFT ; la durée du run final ne se choisit pas dessus |
| 3b | 2026-11-05 | long0, même checkpoint | `+freq_delta`, `+tta_flip`, `+clip_nonneg` | 0.4990 | 0.7223 | comparaison à réglage égal avec une config publiée qui utilise flip et clip ; rien choisi dessus |
| 4 | 2026-11-07 | ctrl_loop (S4D + attention, 2 passes, 9.98M, v8, WSD, 20 000 pas) | `+freq_delta`, sans flip | 0.5099 | 0.7322 | estimer le run final TimeSSM-10M, déjà lancé sur cette architecture ; rien choisi dessus |
| 5 | 2026-11-07 | 20 ablations à 20 000 pas (liste ci-dessous) | `+freq_delta`, sans flip | 0.5077 à 0.5409 | 0.7297 à 0.7828 | mesurer le lien dev → GIFT ; aucune hypothèse choisie dessus, le run final était déjà lancé |
| 6 | 2026-11-08 | TimeSSM-10M, checkpoints de plateau (LR constant) à 20 000 et 35 000 pas | `+freq_delta`, sans flip | 0.5132 / 0.5055 | 0.7369 / 0.7257 | mesurer l'apport de la décroissance WSD et de la durée au plateau ; run en cours, rien choisi dessus |
| 7 | 2026-11-08 | ctrl_loop | `+freq_delta` + flip ; puis + pile RateIN publiée (mix, pool, up 2x3x4, 4 fenêtres) | 0.5076 / 0.4986 | 0.7286 / 0.7213 | mesurer ce que RateIN apporte au modèle patché avant le run final ; rien choisi dessus |
| 8 | 2026-11-08 | TimeSSM-10M, plateau à 60 000 et 100 000 pas | `+freq_delta`, sans flip | 0.5002 / 0.4946 | 0.7215 / 0.7173 | pente GIFT du plateau, pour décider de prolonger le run avant la décroissance (160 000 pas) |
| 9 | 2026-11-09 | TimeSSM-10M, plateau à 120 000, 140 000 et 160 000 pas | `+freq_delta`, sans flip | 0.4992 / 0.5005 / 0.4963 | 0.7201 / 0.7205 / 0.7184 | pente GIFT du plateau ouvert, pour décider quand l'arrêter (choix de l'utilisateur : arrêt au vu de cette courbe) |
| 10 | 2026-11-09 | TimeSSM-10M, branche d160k (plateau jusqu'à 160 000 pas, décroissance WSD de 40 000 pas, modèle à 200 000) | brut ; flip ; flip + clip ; pile RateIN publiée ; pile RateIN + clip | 0.4934 / 0.4904 / 0.4896 / 0.4763 / 0.4759 | 0.7154 / 0.7118 / 0.7112 / 0.6948 / 0.6947 | série complète du modèle livrable ; rien choisi dessus, le corpus v9 était déjà en préparation |
| 11 | 2026-11-10 | Hypothèse 13 à 240 000 pas : bras v9 ; bras v8 (d200k) ; un modèle externe de 7M paramètres passé par le même harnais, comme repère | v9 : brut ; flip ; pile RateIN publiée. d200k : brut. Externe : brut ; flip | 0.4933 / 0.4905 / 0.4804 ; 0.4922 ; 0.4849 / 0.4824 | 0.7160 / 0.7123 / 0.6995 ; 0.7153 ; 0.7047 / 0.7011 | l'hypothèse 13 était déjà tranchée au dev (v9 retenu) ; rien choisi dessus. Le levier suivant (contexte 8192) est choisi sur le dev |
| 12 | 2026-11-11 | Contexte 8192 (c8k, branche de décroissance de v9 à 200k, 40k pas) ; la pile RateIN du modèle externe de 7M | c8k : brut ; flip ; pile RateIN publiée. Externe : pile RateIN publiée | 0.4871 / 0.4855 / 0.4809 ; 0.4814 | 0.7081 / 0.7043 / 0.6992 ; — | le dev (0.5302 contre 0.5268 pour v9) ne retenait pas c8k ; rien choisi sur ce regard. La décision 8192/4096 reste au dev et au coût |
| 13 | 2026-11-12 | Bras corpus v10 (v9 à 200k, décroissance de 40k pas sur v10) | Pile RateIN publiée | 0.4782 | 0.6974 | v10 retenu au dev avant ce regard (0.5263 contre 0.5268 pour v9, critère du déclencheur) ; rien choisi sur GIFT |
| 14 | 2026-11-13 | Multivarié from scratch sur v10m (timessm_10m_mv, d336, 9.81M, 200 000 pas, décroissance WSD comprise) | `+multivariate` : brut ; flip ; pile RateIN publiée | 0.4992 / 0.4967 / 0.4846 | 0.7248 / 0.7209 / 0.7063 | évaluation de fin de run ; le dev l'avait déjà placé derrière l'univarié (0.5731 contre 0.5256 pour d160k) ; rien choisi sur GIFT |
| 15 | 2026-11-14 | 25M en largeur seule (timessm_25m, d560, 4 couches, 24.6M, recette du 10M sur v8) : plateau arrêté à 80 000 pas, branche de décroissance de 40 000 pas (timessm_25m_d80k) | brut ; flip (pile RateIN arrêtée à 6/97) | 0.5006 / 0.4964 | 0.7255 / 0.7196 | évaluation de clôture ; le dev l'avait déjà placé derrière le 10M (0.5748 contre 0.5256 pour d160k) ; rien choisi sur GIFT |
| 16 | 2026-11-28 | Checkpoint publié (d160k) sur la nouvelle machine, et la même inférence avec `causal_horizon` (un jeton d'horizon ne lit rien après sa position), sans réentraînement | flip ; flip + masque causal sur l'horizon | 0.4904 / 0.4907 | 0.7118 / 0.7122 | contrôle de reproduction et contrôle d'absence de coût ; le critère (moins de 0.5 % de perte) était écrit avant ; rien de réglé sur GIFT, à revérifier sur le dev dès que le corpus est reconstruit |
| 17 | 2026-12-06 | Tronc v3 (`ConditionedSSM`, 9.62M, corpus v13 puis v14), chaque série lue seule : poids finaux du premier temps (`trunk_v13`, 200 000 pas, contexte 4 096) ; poids finaux du second temps (`trunk_32k`, 40 000 pas de plus à contextes mêlés jusqu'à 32 768) lus jusqu'à 4 096, puis jusqu'à 32 768 | brut | 0.4898 / 0.4876 / 0.4752 | 0.7115 / 0.7092 / 0.6970 | regard demandé pendant le troisième temps, pour voir ce que la recette à items fait à l'univarié ; rien choisi dessus, le troisième temps tournait déjà sur une config figée |
| 18 | 2026-12-08 | Tronc v3, poids `trunk_8_5k_avg` (moyenne simple des fins de `trunk_4` et `trunk_8`, corpus v14), lus par le lecteur d'items du runner fev (`scripts/evaluate_gift_items.py`, TimeJEPA 27609b9) : items entiers, fenêtres du découpage officiel, contexte jusqu'à 32 768 | flip + la règle d'inférence retenue sur fev-bench (`floor,round,start,steps,shut,rest,counter`) ; flip seul, sans règle | 0.4705 / 0.4717 | 0.6945 / 0.6945 | évaluation de clôture demandée par l'utilisateur : les règles choisies sur fev-bench, lues telles quelles sur GIFT-Eval ; rien choisi dessus, les poids et la règle étaient fixés avant |
| 19 | 2026-12-09 | Tronc v3, poids `trunk_9_10k` (10 000 pas de plus depuis `trunk_8_5k_avg`, corpus v15 : la famille fev-bench rééchantillonnée y entre), lus comme au regard 18 (TimeJEPA 834d652) ; et RateIN sur les items (`--mixture`) mesuré sur les poids `trunk_8_5k_avg`, 89 configs sur 97 (les 8 plus lourdes en attente) | flip + règle ; flip + règle + RateIN sur les items (89 configs, rapport à la lecture sans RateIN sur les mêmes) | 0.4691 ; ×1.0020 | 0.6926 ; ×1.0000 | évaluation de clôture demandée par l'utilisateur, avec et sans RateIN, pour décider si le modèle sort avec ; rien choisi dessus : poids retenus sur fev-bench (48.16), règle fixée avant ; passes RateIN de `trunk_9_10k` en cours |

Regard 1 contre TimeSSM-2.5M nu (0.5451) : écart total +0.2 % en log. Gains sur les horizons
longs (−1.4 %) et moyens (−0.8 %), bizitobs en tête ; perte sur les horizons courts (+2.4 %).

Regard 2 contre le regard 1 : −4.2 % en log (dev : −9.3 % contre la moyenne des bases), donc
environ la moitié du gain du dev passe sur GIFT. Gain sur les trois termes, le court en tête
(short −5.0 %, medium −3.7 %, long −2.7 %) ; D seule fréquence sans gain (+0.5 %) ;
covid_deaths/D/short (×1.47) et solar/W/short (×1.21) en perte. Couverture 80 % : 0.792.

Regard 3 contre le regard 2 : −3.8 % (dev : −3.7 %, 0.5469 contre 0.5678), le gain du dev passe
presque entier, contre la moitié au regard 2. Gain sur les trois termes (short −4.4 %, medium
−3.1 %, long −2.8 %) ; D (−6.1 %) et M (−6.2 %) en tête, us_births et covid_deaths/D/short
(×0.73) regagnent ; ett2/D/short seul en perte nette (×1.11). Couverture 80 % : 0.792.

Regard 3b : flip + clip à zéro, −0.9 % sur le brut. La couverture du quantile 0.1 passe à 0.182 :
le clip pose q10 à 0 sur les séries intermittentes, et les cibles nulles comptent comme sous q10.

Regard 4 contre le regard 3 : +1.3 % (dev : −0.8 %, 0.5427 contre 0.5469) ; contre le regard 2 :
−2.6 % pour −4.4 % au dev, environ 60 % du gain du dev passe. À 20 000 pas, l'architecture et v8 ne
rattrapent pas le doublement des pas de long0 : la durée passe mieux sur GIFT que le reste. Perte
sur les trois termes face à long0 (short +1.0 %, medium +1.5 %, long +1.6 %) ; 10S (+7.4 %) et 5T
(+3.4 %) en tête des pertes (bizitobs, bitbrains), A (−3.5 %) et 10T en gain. Couverture 80 % : 0.800,
q10 0.091 : la meilleure calibration des quatre regards.

Regard 5, CRPS GIFT (dev entre parenthèses) : ctrl_delta 0.5077 (0.5481), wsd0 0.5115 (0.5586),
lr1e3 0.5118 (0.5640), c7_0 0.5124 (0.5574), cl2_0 0.5129 (0.5608), c8_0 0.5134 (0.5567),
delta0 0.5141 (0.5599), s4d352_0 0.5150 (0.5597), dloop0 0.5157 (0.5739), c7_1 0.5161 (0.5667),
cm7_0 0.5164 (0.5651), delta1 0.5165 (0.5594), s4d5h6_0 0.5171 (0.5637), loop0 0.5174 (0.5572),
half0 0.5179 (0.5564), loop4_0 0.5195 (0.5609), causal1 0.5223 (0.5731), selh0 0.5234 (0.5649),
sel0 0.5286 (0.5790), cfree0 0.5409 (0.6239). Sur les 21 runs causaux à 20 000 pas avec perte de
contexte (regards 2, 4, 5) : corrélation 0.74 en log, pente 0.49 : 1 % de dev vaut 0.5 % de GIFT.
Écart de graine sur GIFT 0.2 à 0.7 % (causal0/1, delta0/1, c7_0/1), sous celui du dev. ctrl_loop et
ctrl_delta à égalité (0.4 %). Boucles −1.0 % sur causal0/1 (loop0), delta −1.5 % ; dloop0, rejeté
au dev, à 0.5157 : sa pénalité au dev ne passe pas. Sélectif mauvais sur les deux, rejet solide.
half0 +1.1 % sur c7_0 alors qu'il gagne au dev : le nombre de séries compte sur GIFT. La perte de
contexte reste le plus gros levier (cfree0 +3.4 % sur causal0). La durée seule (long0, 40 000 pas,
0.5036) bat toutes les variantes à 20 000 pas : c'est le levier que le run final exploite.

Regard 6 : le plateau de 20 000 pas et ctrl_loop sont le même run jusqu'à 16 000 pas (même graine,
même recette) ; la décroissance de ctrl_loop vaut −0.6 % sur GIFT (0.5132 → 0.5099) pour −1.7 % au
dev (0.5523 → 0.5427), le ratio de transfert habituel. Le plateau de 35 000 pas fait 0.5055, −1.5 %
sur celui de 20 000, alors que son dev (0.5520) est un creux du plateau : le dev bruité du plateau ne
dit rien du GIFT à ce stade. La durée passe mieux que la décroissance. Couverture 80 % 0.801-0.803.

Regard 7 : flip −0.45 % sur le brut (0.5099 → 0.5076). RateIN −1.8 % sur le flip (0.4986), contre −6 %
sur TimeSSM-2.5M : le contexte de 4096 pas laisse moins à gagner. Gain nul sur le court (+0.1 %, 55
configs), −4.5 % sur le moyen et −3.7 % sur le long ; 5T et 10S à −10 % (bizitobs_l2c/5T/long ×0.47),
W +6 % et A +2.8 % en perte (solar/W/short ×1.68, ett1/H ×1.12-1.15). 29 configs sur 97 surtout
décimées. Couverture 80 % 0.786, q10 0.104. Durée : 3 h 35 contre 26 min pour le flip seul, M4
en tête.

Regard 8 : courbe du plateau 0.5132 / 0.5055 / 0.5002 / 0.4946 à 20k / 35k / 60k / 100k, soit −1.9 %,
−1.35 % et −1.5 % par doublement des pas : pas de saturation visible. Couverture 80 % 0.803-0.806.

Regard 9 : 0.4946 / 0.4992 / 0.5005 / 0.4963 à 100k / 120k / 140k / 160k. La pente de −1.5 % par
doublement s'arrête après 100k : de 100k à 160k, l'écart reste dans ±1 %, ce qui correspond au bruit
d'un itéré pris à LR constant. Le dev du plateau stagne aussi depuis 105k (0.5265 puis 0.5315 à
0.5347). Au LR de 5e-4, le plateau n'apprend plus rien que GIFT voie. La suite de la courbe se lit
sur les branches décrues, pas sur le plateau. Couverture 80 % 0.801-0.802.

Regard 10 : la décroissance vaut −0.6 % sur le plateau de 160k (0.4963 → 0.4934), comme à 20k ; elle ne
gagne que 0.2 % sur le meilleur plateau (100k, 0.4946). Le flip apporte −0.6 % et RateIN −2.9 % sur le flip
(0.4904 → 0.4763), contre −1.8 % sur ctrl_loop (regard 7) : le modèle long tire plus de la pile. Le clip
apporte −0.1 %, mais q10 passe à 0.188 et l'intervalle 80 % à 0.706. Couverture de la pile sans clip :
q10 0.101, q90 0.894, intervalle 80 % 0.793. Repères de la copie du classement du 2026-09-06 : TiRex-2-Pretrained
(82.5M) 0.4669, TiRex-2-Zeroshot (82.5M) 0.4781, TiRex (35M) 0.4885, FlowState-9.1M 0.5019. Timestral-5M
(0.479) a été relevé plus tard sur le classement en ligne et ne figure pas dans cette copie.

Regard 11 : à 240k, les trois modèles sont à égalité en brut : v9 0.4933, d200k 0.4922, d160k 0.4934 (regard 10).
Le gain de v9 au dev (−1.6 % sur d200k) ne passe pas sur GIFT, pas plus que les 40k pas de plus de d200k.
Le flip donne le même résultat sur v9 et sur d160k (0.4905 contre 0.4904). Mais la pile RateIN rapporte moins sur
v9 : 0.4804 contre 0.4763, +0.9 %. Une seule config explique les trois quarts de cet écart, solar/W/short, que
RateIN multiplie par 1.69 sur v9.

Effet de RateIN sur v9, config par config, contre le flip seul : −3.8 % de gains et +1.8 % de pertes, soit −2.0 %
net. Sur d160k, c'était −4.0 % et +1.1 %. Les pertes viennent de W, A et ett1/H. Les gains viennent de 5T
(−11.6 %) et de 10S (−8.8 %), sur les termes moyen et long.

Le modèle externe de 7M paramètres fait 0.4849 en brut par notre harnais, à égalité exacte avec sa propre boucle,
et 0.4824 avec le flip : environ 1.7 % devant v9. Sa pile RateIN est encore en cours.

Couverture de la pile v9 : q10 0.098, q90 0.896, intervalle 80 % 0.798.

Regard 12 : en brut, c8k gagne 1.3 % sur v9 (0.4871 contre 0.4933), surtout sur 10S (−7.4 %) et 5T (−5.0 %),
aux termes moyen et long. Le flip garde l'écart (0.4855 contre 0.4905). Avec la pile RateIN, l'écart disparaît :
0.4809 contre 0.4804 (+0.1 %), 0.4763 pour d160k. RateIN rapporte −0.9 % sur c8k contre −2.0 % sur v9 : sur 5T
−7.9 % contre −11.6 %, sur 10S +1.5 % contre −8.8 %, sur les configs multivariées −3.1 % contre −5.2 %. Le
contexte long et la remontée de cadence de RateIN prennent la même chose : voir plus de passé à la cadence
du modèle. Contre le modèle externe de 7M avec la même pile (0.4814) : égalité globale, c8k devant sur 10T,
5T et H (−3 à −4 %) et sur les termes moyen et long, derrière sur W (+15 %), A (+7 %), 10S (+3 %) et le terme
court (+2.3 %). Couverture de c8k avec la pile : q10 0.097, q90 0.895, intervalle 80 % 0.797. Celle du modèle
externe : intervalle 80 % 0.784.

Regard 13 : v10 fait 0.4782 avec la pile, contre 0.4804 pour v9 (−0.5 %) et 0.4763 pour d160k (+0.4 %).
Contre v9, le gain est réparti : M −2.0 %, W −1.8 %, 10S −1.5 %, Q −1.1 %, A +1.3 %, terme court −0.7 %.
Contre d160k, W reste derrière (+8.1 %), comme pour tous les bras repris de v9. Contre le modèle externe
de 7M avec la même pile (0.4814) : −0.7 %, devant sur 5T, 10T et H (−3 à −5 %), derrière sur W (+13 %)
et A (+4 %). Couverture : q10 0.101, q90 0.895, intervalle 80 % 0.795.

Regard 14 : le multivarié à 200k est derrière d160k dans les trois réglages : brut +1.2 % (0.4992 contre 0.4934),
flip +1.3 % (0.4967 contre 0.4904), pile RateIN +1.7 % (0.4846 contre 0.4763) ; +1.3 % contre v10 (0.4782).
Avec la pile, par fréquence : A +20.6 % (1 config), Q +8.0 % (1), W +6.5 %, 10S +5.5 %, M +4.9 %, H +1.2 %,
5T +0.8 %, 15T +0.7 %, 10T −0.7 %, D −1.1 %. Cinq configs portent 57 % de l'écart : solar/W/short (+55 %),
m4_yearly (+21 %), us_births/W (+13 %), m4_hourly (+11 %), us_births/M (+11 %). Sur les 43 configs
multivariées, le modèle est devant d160k en brut (−0.5 %) et en flip (−0.7 %), derrière avec la pile (+0.8 %) ;
sur les 54 univariées, derrière partout (+2.6 %, +2.9 %, +2.5 %). RateIN rapporte −2.4 % sur le flip, contre
−2.9 % sur d160k : −4.4 % contre −5.9 % sur les configs multivariées. En brut, W est devant (−6.1 %) et M, Q, A
derrière (+14 %, +12 %, +24 %) : le déficit des basses fréquences du tirage (hypothèse 14) se voit sur M, Q et A.
Couverture : intervalle 80 % 0.812 en brut, 0.819 en flip, 0.795 avec la pile (q10 0.104, q90 0.899).

Regard 15 : le 25M en largeur seule est derrière d160k, en brut +1.5 % (0.5006 contre 0.4934) et en flip +1.2 %
(0.4964 contre 0.4904) ; MASE +1.4 % et +1.1 %. Sa perte d'entraînement est 1 % sous celle du 10M à pas égal,
mais son dev est au-dessus à partir de 40 000 pas (0.5484 contre 0.5330 à 80 000) et se dégrade pendant la
décroissance (0.5748 à 120 000) : la capacité ajoutée colle au corpus sans mieux généraliser. La comparaison
n'est pas à durée égale (120 000 pas contre 200 000 pour d160k). La pile RateIN n'a pas été menée au bout : le
brut ne laissait pas attendre mieux que 0.4763. Couverture : intervalle 80 % 0.805 en brut, 0.812 en flip.

Regard 16 : sur la machine louée le 28 novembre (torch 2.15), le checkpoint publié redonne 0.4904 / 0.7118 avec le flip,
les chiffres du regard 9 à la quatrième décimale. Avec le masque causal sur l'horizon, posé à l'inférence sur
des poids entraînés sans lui : 0.4907 / 0.7122, soit +0.06 % sur les deux métriques ; court +0.2 %, moyen et
long −0.04 % ; la pire config est bizitobs_application/10S/short (+9 %), la meilleure jena_weather/H/long
(−1.7 %). La prévision publiée ne se sert donc presque pas du droit qu'a un jeton d'horizon de lire les suivants.
Le masque est retenu pour les items de la greffe (branche v3), pour une raison de structure : la prévision d'un
pas ne doit pas dépendre du plan d'actions qui le suit. Le modèle publié reste évalué sans lui.

Regard 17 : le tronc v3, entraîné pour lire des items (un pas sur deux), lu ici une série à la fois, en brut
seulement (ni flip ni RateIN : la pile n'a pas été passée). À contexte égal (4 096), le premier temps est à
0.4898 contre 0.4934 pour d160k en brut (−0.7 %, MASE −0.5 %) : −1.1 % sur les 54 configs univariées (MASE à
égalité), −0.3 % sur les 43 multivariées (MASE −1.2 %). L'avance tient à W (−12.7 % sur 8 configs :
electricity/W 0.58, ett2/W 0.77, ett1/W 0.86, solar/W 0.91) ; sur les 89 autres configs le tronc est à +0.4 %.
Derrière : 5T +3.5 % (bitbrains_fast_storage/5T +8 à +17 %), m4_hourly +17 %, bizitobs_service/10S/medium +22 %.
Trois choses changent à la fois contre d160k (corpus, tronc plus profond et plus étroit, items) : le regard dit
leur somme, pas la part de chacune.

Le second temps gagne 3.0 % sur le premier (0.4752 contre 0.4898, MASE −2.0 %), en deux parts mesurées
séparément. Les poids, lus au même contexte de 4 096 : −0.45 % (0.4876 ; M −2.6 %, W −1.3 %, le reste à moins de
1 %). Le contexte long, mêmes poids lus jusqu'à 32 768 : −2.5 % (MASE −1.7 %), sur 10S (−16.4 %), 5T (−7.1 %)
et H (−1.4 %), aux termes moyen (−6.2 %) et long (−3.8 %) ; rien sur W, M, Q, A, dont les séries tiennent
dans 4 096 pas, +0.1 % sur D. Les 12 configs bizitobs portent 78 % de ce gain (bizitobs_service/10S/medium 0.55,
bizitobs_l2c/5T/long 0.61, /medium 0.73, bizitobs_application/10S/medium 0.76) ; sans elles le contexte long
vaut −0.7 %. Il coûte sur ett1/H (+7 % au terme moyen, +10 % au long) et bitbrains_fast_storage/5T (+5 à +8 %).
BOOM, entré dans le corpus au second temps (un dixième des tirages réels), ne se voit pas à contexte égal sur 10S ni sur 5T (+0.3 % et 0.0 %).
Contre d160k en brut, le second temps lu long est à −3.7 % (MASE −2.6 %) : −2.5 % sur les univariées, −5.1 % sur
les multivariées ; 61 configs devant de plus de 1 %, 20 derrière. Couverture de l'intervalle à 80 % : 0.808
(premier temps), 0.808 (second temps à 4 096), 0.813 (à 32 768 ; q10 0.085, q90 0.898).

Ce 0.4752 brut n'est pas comparable aux 0.4763 de la pile publiée : au regard 12, le gain brut du contexte 8192
disparaissait sous la pile, le contexte long et la remontée de cadence de RateIN prenant la même chose (10S et
5T, termes moyen et long). Outils : `gift_raw.py` (bloc `model` de la config du run passé au harnais), passes
faites à côté du troisième temps, harnais TimeJEPA 14899ec, TimeSSM 312ae51.

Regard 18, première passe (8 décembre, terminée à 21 h 55) : **0.4705** (MASE 0.6945) sur les 97 configs, avec
la règle entière choisie sur fev-bench et le flip. Contre le second temps lu brut jusqu'à 32 768 (regard 17,
0.4752) : −1.0 % (MASE −0.4 %), 38 configs devant de plus de 1 %, 25 derrière. Par cadence : D −3.4 %
(covid_deaths/D/short 0.62, la règle des compteurs), 5T −2.2 %, W −1.9 %, M −1.5 %, H −1.0 % ; 10S +6.7 %
(bizitobs_application/10S/medium 1.24, bizitobs_service/10S/medium 1.10), 10T +1.1 %. Univariées −1.6 %,
multivariées −0.3 %. Deux choses changent à la fois contre le regard 17 (les poids : trois phases de plus ; la
lecture : items entiers et règle) : la seconde passe, sans règle, donne la part de la règle. Arrêtée à la main
à 22 h 46 (28 configs sur 97) pour laisser la carte à `trunk_9`, reprise à 23 h 11 à côté de lui, terminée le
9 décembre à 0 h 10 : **0.4717** (MASE 0.6945). La règle vaut donc −0.25 % de CRPS et rien sur le MASE : 6
configs devant de plus de 1 %, 3 derrière ; covid_deaths/D/short 0.79 (les compteurs), car_parts/M/short 0.97,
solar/H 0.98 aux trois horizons ; bitbrains_rnd derrière (5T/long 1.08, H/short 1.06, 5T/medium 1.05).
Univariées −0.6 %, multivariées +0.2 %. Le reste de l'écart au regard 17 (−0.7 %, MASE −0.4 %, 36 configs
devant, 26 derrière) vient des poids, du flip et de la lecture par items entiers, non séparés.
Repères du classement officiel sous 10M : PDM-Femto 0.4676, TimeH2O-v1-tiny 0.4683, TimeSSM-10M publié 0.4763.
Résultats : archive `gift_raw/trunk_8_5k_avg_whole_counter/` et `gift_raw/trunk_8_5k_avg_bare/`.

Regard 19, première partie (9 décembre, lue à 10 h) : `trunk_9_10k` sous la règle et le flip, sans RateIN,
**0.4691** (MASE 0.6926) sur les 97 configs. Contre `trunk_8_5k_avg` lu de la même façon (regard 18, 0.4705) :
CRPS ×0.9971, MASE ×0.9972 ; apparié config par config −0.29 % ± 0.26 (t −1.1), 40 configs devant, 43
derrière : dans le bruit. Multivariées −0.5 %, univariées −0.1 % ; bizitobs_l2c/5T/long 0.85 et /medium 0.90,
covid_deaths/D/short 0.91 ; bitbrains_rnd/5T/long 1.07 et /medium 1.07, us_births/M/short 1.04. Les poids ont
été retenus sur fev-bench (48.16 contre 47.72 sur les 100 tâches, apparié −0.84 % ± 0.21), pas ici.
RateIN sur les items (`--mixture` : chaque item relu aux cadences de la pile publiée, éventails moyennés sous
les poids d'un mélange ajusté sur des fins d'historique tenues à l'écart), mesuré sur les poids `trunk_8_5k_avg`
à côté de l'entraînement, 89 configs (toutes sauf electricity 15T ×3 et H/short, loop_seattle/5T ×3,
bitbrains_fast_storage/5T/short) : CRPS ×1.0020, MASE ×1.0000 contre la lecture sans RateIN sur les mêmes
configs ; apparié +0.20 % ± 0.68 (t +0.3), 28 devant, 50 derrière, 11 égales. Deux gains portent la moyenne
(bizitobs_l2c/5T/long 0.63, /medium 0.76) ; sans eux les 87 autres perdent 1.1 %. Par cadence : 5T 0.923, 15T
0.998, H 1.006, D 1.012, 10S 1.022, 10T 1.023, W 1.025 ; horizon long 0.982, moyen 0.989, court 1.014. Pour le
10M publié, la pile RateIN valait −2.9 % (0.4904 → 0.4763) : le tronc lit des items entiers jusqu'à 32 768
points et a déjà l'essentiel de ce que le rééchantillonnage apportait. Coût : 4 à 11 fois la lecture sans.
À égalité de lecture, `trunk_9_10k` sans RateIN (0.4691) contre le 10M publié sans RateIN (0.4904) : −4.3 %.
Résultats : archive `gift_raw/trunk_9_10k_rule/` et `gift_raw/trunk_8_5k_avg_whole_counter_mix/`. Restent à
lire : RateIN sur `trunk_9_10k` (89 configs puis les 8 lourdes) et les 8 lourdes des poids `trunk_8_5k_avg`.

Regard 19, deuxième partie (9 décembre, lue à 12 h 55) : RateIN sur les items pour `trunk_9_10k`, mêmes 89
configs : CRPS ×1.0058, MASE ×1.0032 contre sa lecture sans RateIN ; apparié +0.58 % ± 0.55 (t +1.0), 33 configs
devant, 49 derrière, 7 égales ; 13 mieux de plus de 1 %, 31 moins bien de plus de 1 %. Les deux mêmes configs
portent ce qui est gagné (bizitobs_l2c/5T/long 0.74, /medium 0.84) ; sans elles les 87 autres perdent 1.14 % ±
0.38 (t +3.0). Par cadence : 5T 0.950, 15T 0.998, M 0.994, H 1.011, 10S 1.011, D 1.016, 10T 1.020, W 1.027 ;
horizon long 0.988, moyen 0.994, court 1.017 ; multivariées 0.993, univariées 1.017. Si les 8 configs lourdes ne
bougeaient pas : 0.4716 avec RateIN contre 0.4691 sans. Sur fev-bench, la même lecture coûte au tronc (85 tâches
légères : 47.6 avec contre 48.5 sans, apparié +1.64 % ± 0.98, 27 devant, 42 derrière, 16 égales). Rien n'est
choisi ici : RateIN n'est pas retenu comme règle d'inférence du tronc sur fev-bench, et la sortie avec ou sans
reste à trancher par l'utilisateur. Résultats : archive `gift_raw/trunk_9_10k_rule_mix/`. Restent à lire : les 8
configs lourdes avec RateIN pour `trunk_9_10k` et pour `trunk_8_5k_avg`.

Regard 20 (9 décembre, lu à 21 h 25) : `trunk_10_10k` (10 000 pas de plus sur le corpus v16, depuis
`trunk_9_10k`) sous la règle et le flip, sans RateIN, **0.4671** (MASE 0.6894) sur les 97 configs. Contre
`trunk_9_10k` lu de la même façon (regard 19, 0.4691) : CRPS ×0.9956, MASE ×0.9953 ; apparié config par config
−0.44 % ± 0.14 (t −3.1), 67 configs devant, 27 derrière, 3 égales ; 20 mieux de plus de 1 %, 5 moins bien de
plus de 1 %. Les 56 configs des dix sources que v16 donne coupées avant leur portion de test : −0.56 % ± 0.16
(t −3.5), 41 devant, 14 derrière ; les 41 autres : −0.27 % ± 0.26 (t −1.1), 26 devant, 13 derrière. Par
cadence : 10S 0.990, 5T 0.990, M 0.995, D 0.996, 10T 0.997, H 0.997, W 0.997, 15T 0.998 ; multivariées 0.993,
univariées 0.998 ; horizon long 0.993, moyen 0.993, court 0.997. Extrêmes : bizitobs_application/10S/medium
0.936, bizitobs_l2c/5T/long 0.942 et /medium 0.960, us_births/M/short 0.962 ; bitbrains_fast_storage/5T/medium
1.040, m4_hourly/H/short 1.031, us_births/W/short 1.023. Rien n'est choisi ici : sur fev-bench, les mêmes poids
font 48.29 contre 48.16 sur les 100 tâches (apparié −0.27 % ± 0.13, t −2.1, 56 tâches devant, 40 derrière).
Résultats : archive `gift_raw/trunk_10_10k_rule/`.

Regard 21 (10 décembre, lu à 5 h 20) : `trunk_11_10k` (10 000 pas de plus sur le corpus v17, depuis
`trunk_10_10k`) sous la règle et le flip, sans RateIN, **0.4687** (MASE 0.6924) sur les 97 configs. Contre
`trunk_10_10k` lu de la même façon (regard 20, 0.4671) : CRPS ×1.0035, MASE ×1.0044 ; apparié config par config
+0.35 % ± 0.22 (t +1.6), 43 configs devant, 53 derrière, 1 égale ; 9 mieux de plus de 1 %, 16 moins bien de
plus de 1 %. Tout l'écart est sur les 12 configs bizitobs : +3.18 % ± 1.18 (t +2.7), 11 derrière sur 12 ; les
85 autres : −0.05 % ± 0.14 (t −0.3), 42 devant, 42 derrière. Les 56 configs des dix sources coupées avant leur
portion de test : +0.57 % ± 0.25 (t +2.3), 22 devant, 33 derrière ; les 41 autres : +0.06 % ± 0.38 (t +0.2).
Contre `trunk_9_10k` (regard 19, 0.4691) : −0.08 % ± 0.17 (t −0.5), 54 devant, 41 derrière ; hors bizitobs
−0.31 % ± 0.15 (t −2.0), bizitobs +1.49 % ± 0.70. Par cadence : 10S 1.031, 5T 1.006, 10T 1.004, H 1.002,
M 1.002, D 1.000, 15T 1.000, W 1.000 ; multivariées 1.008, univariées 1.000 ; horizon moyen 1.010, long 1.003,
court 1.001. Extrêmes : bitbrains_rnd/5T/long 0.956, electricity/W/short 0.961, bitbrains_rnd/5T/medium 0.962 ;
bizitobs_l2c/5T/long 1.115, bizitobs_application/10S/medium 1.107, bizitobs_l2c/5T/medium 1.071 (les trois
configs qui portaient le gain du regard 20 : 0.942, 0.936, 0.960). Rien n'est choisi ici : sur fev-bench, les
mêmes poids font 48.55 contre 48.29 sur les 100 tâches (apparié −0.50 % ± 0.12, t −4.2, 64 tâches devant,
36 derrière). Résultats : archive `gift_raw/trunk_11_10k_rule/`.
