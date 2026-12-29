# Reconnaissance multimodale des émotions dans la parole
### Fusion audio-vidéo, généralisation et calibration

On compare trois familles de modèles qui prédisent l'émotion d'une personne qui parle :
**audio seul**, **vidéo (visage) seule**, et **fusion** (précoce et tardive). L'étude porte sur la
**fiabilité** : généralisation à d'autres personnes et à un autre corpus, honnêteté de la confiance,
explications, biais, et reproductibilité.

| | |
|---|---|
| Entraînement | **RAVDESS** (24 acteurs, 12 F / 12 H), clips audio+vidéo de parole |
| Généralisation | **CREMA-D** (91 acteurs, autre studio, autres phrases). Lancement publié : sous-échantillon de 1 539 clips couvrant les 91 acteurs |
| Classes | 6 émotions communes : neutral, happy, sad, angry, fearful, disgust |
| Protocole | CV **par acteur** (6 folds × 5 graines) + RAVDESS → CREMA-D (5 graines) |
| Ce qui est entraîné | **Encodeurs pré-entraînés gelés** (AST sur AudioSet, ResNet-50 sur ImageNet) **+ têtes temporelles entraînées** (BiGRU ou petit Transformer). Aucun fine-tuning des encodeurs, pas d'entraînement de bout en bout. |


## Résultats (vraies données)

Lancement du 22/12/2026 sur CPU. RAVDESS complet : 1 056 clips, 24 acteurs. CREMA-D : 1 539 clips sur
7 442, tirés par acteur pour couvrir les 91 acteurs. Tous les chiffres sont des moyennes sur 5 graines,
avec un IC 95 % de Student. Hasard = 16,7 % d'UAR (rappel moyen non pondéré).
Détails et figures : [`RESULTATS.md`](RESULTATS.md) et le dossier [`resultats/`](resultats/).

**1. RAVDESS, validation croisée par acteur** (les acteurs de test ne sont jamais vus à l'entraînement)

| Modèle | UAR % [IC 95 %] | ECE avant → après temperature scaling | Écart F − M (UAR, points) [IC 95 % bootstrap acteurs] |
|---|---|---|---|
| Audio seul | 57,1 [55,0 ; 59,1] | 0,109 → 0,069 | +1,3 [−4,5 ; +7,0] |
| Vidéo seule | 52,8 [51,3 ; 54,2] | 0,082 → 0,087 | −0,7 [−11,2 ; +10,8] |
| **Fusion précoce** | **66,7 [64,8 ; 68,6]** | 0,112 → 0,076 | +1,6 [−7,4 ; +11,6] |
| Fusion tardive | 63,1 [59,8 ; 66,5] | 0,083 → 0,071 | +1,3 [−4,4 ; +6,9] |

La fusion précoce gagne +9,6 points d'UAR sur l'audio seul, IC [+4,4 ; +14,5] (écart apparié, bootstrap
sur les acteurs). Sur RAVDESS, aucun écart de genre n'est significatif.

**2. Généralisation RAVDESS → CREMA-D : avec et sans adaptation**

| Modèle | UAR % sans adaptation | UAR % avec adaptation* | ECE après TS : sans → avec | Écart F − M avec adaptation |
|---|---|---|---|---|
| Audio seul | 22,9 [21,2 ; 24,5] | 37,1 [35,3 ; 39,0] | 0,405 → 0,220 | +5,6 [+1,7 ; +9,5] |
| Vidéo seule | 18,5 [17,0 ; 19,9] | 32,5 [31,2 ; 33,8] | 0,132 → 0,187 | −0,4 [−5,3 ; +4,8] |
| Fusion précoce | 20,1 [17,8 ; 22,3] | **42,7 [41,4 ; 44,0]** | 0,470 → 0,220 | +4,9 [−0,7 ; +10,3] |
| Fusion tardive | 22,8 [20,5 ; 25,1] | 38,9 [37,2 ; 40,7] | 0,408 → 0,234 | +5,1 [+1,2 ; +9,0] |

\* **Adaptation de domaine non supervisée** (`eval.target_standardize: true`) : on aligne la moyenne et
l'écart-type de chaque dimension des vecteurs CREMA-D sur ceux de RAVDESS. Aucune étiquette CREMA-D n'est
utilisée, mais **les statistiques sont calculées sur les clips de test eux-mêmes** (adaptation transductive).
Le chiffre sans adaptation (~20 %) est le vrai score de transfert direct. Le chiffre avec adaptation (~43 %)
suppose qu'on dispose des enregistrements du nouveau corpus, sans leurs étiquettes.

**À retenir.**
* La fusion aide nettement dans le même corpus.
* Le transfert direct vers un autre corpus échoue : les modèles s'effondrent sur une ou deux classes.
* Hors domaine, la confiance n'est plus honnête : l'ECE monte de ~0,07 à 0,2–0,5, et la température
  apprise sur RAVDESS ne suffit pas.
* Un piège rencontré en chemin : sans normalisation du volume, l'audio prédisait « fearful » pour 92 % de
  CREMA-D, enregistré ~4× plus fort (détails en section 7).

![Diagrammes de fiabilité, RAVDESS → CREMA-D](resultats/real_cpu/fig_reliability_cross.png)

---

## 1. Données et licences (à lire avant de commencer)

| Corpus | Licence | Accès | Taille |
|---|---|---|---|
| RAVDESS — Livingstone & Russo, *PLoS ONE* 2018, [Zenodo 1188976](https://zenodo.org/records/1188976) | **CC BY-NC-SA 4.0** : usage non commercial, citation obligatoire, partage dans les mêmes conditions | libre, sans inscription | 24 × ~550 Mo (`Video_Speech_Actor_XX.zip`) |
| CREMA-D — Cao et al., *IEEE TAC* 2014, [GitHub](https://github.com/CheyneyComputerScience/CREMA-D) | **ODbL 1.0** (base) + **DbCL 1.0** (contenu) : citation et partage à l'identique des bases dérivées | libre, fichiers en **Git LFS** | ~6 Go (AudioWAV + VideoFlash) |

Un projet académique non commercial respecte ces deux licences. Il ne faut **pas** redistribuer les
vidéos, et il faut citer les deux articles (références en bas). Ce dépôt ne contient aucune donnée de ces corpus :
seulement le code (licence dans [`LICENSE`](LICENSE)) et des résultats agrégés (tables, figures).
Les figures Grad-CAM montrent des visages moyens et quelques images d'acteurs RAVDESS : ce sont des extraits
illustratifs, couverts par la licence CC BY-NC-SA 4.0 de RAVDESS, avec attribution à Livingstone & Russo (2018).

```bash
bash scripts/download_ravdess.sh data/RAVDESS     # ne garde que les fichiers 01-01-*.mp4 (audio+vidéo, parole)
bash scripts/download_cremad.sh  data/CREMA-D     # nécessite git-lfs
```

> Si le quota LFS de GitHub est dépassé pour CREMA-D, réessayez plus tard. Le code attend
> seulement `AudioWAV/*.wav`, `VideoFlash/*.flv` (ou `VideoMP4/*.mp4`) et `VideoDemographics.csv`.

## 2. Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # version GPU adaptée : https://pytorch.org
pip install -r requirements.txt
# ffmpeg doit être installé (apt install ffmpeg / brew install ffmpeg / conda install ffmpeg)
python -m pytest -q                    # 9 tests : découpage sans fuite, métriques, calibration…
```

**Test complet en 2 minutes sans télécharger les données** (corpus synthétique, encodeurs aléatoires, CPU) :

```bash
python -m emo.synthetic --out data/synthetic
python -m emo.cli all --config configs/smoke.yaml
# -> runs/smoke/report/report.md
```

Les chiffres du test synthétique ne veulent rien dire. Ce test vérifie seulement que toute la chaîne tourne.

## 3. Lancer sur Google Colab (recommandé : GPU gratuit)

1. Déposez `emo-mm.zip` à la racine de votre Google Drive.
2. Ouvrez `notebooks/emo_colab.ipynb` dans Colab (`Fichier > Importer un notebook`) et choisissez un GPU T4.
3. Lancez `Exécution > Tout exécuter`.

Le cache et les résultats sont écrits dans `MyDrive/emo-mm-work/`. Si Colab se déconnecte, relancez
*Tout exécuter* : les étapes terminées sont sautées, et l'extraction reprend où elle s'était arrêtée. À la fin,
le notebook affiche le rapport et télécharge `resultats_<exp>.zip`.

## 4. Tout relancer (machine locale)

```bash
bash scripts/run_all.sh configs/default.yaml
```

ou étape par étape (chaque étape reprend là où elle s'est arrêtée) :

| Étape | Commande | Produit |
|---|---|---|
| Index | `python -m emo.cli index` | `runs/<exp>/index_{ravdess,cremad}.csv` |
| 1. Prétraitement | `python -m emo.cli preprocess` | `cache/<corpus>/audio/*.npz` (16 kHz + log-Mel), `faces/*.npz` (visages JPEG), `preprocess_qc_*.csv` |
| 2. Encodeurs | `python -m emo.cli extract` | `cache/<corpus>/feats_{audio,video}_<encodeur>.pt` |
| 3-4. CV par acteur | `python -m emo.cli cv` | `predictions_cv.csv.gz`, `runs_cv.csv`, checkpoints |
| Généralisation | `python -m emo.cli cross` | `predictions_cross.csv.gz`, `runs_cross.csv` |
| Interprétabilité | `python -m emo.cli interpret` | `report/interpret_*.png`, `interpret_per_clip.csv` |
| Rapport | `python -m emo.cli report` | `report/report.md`, tables CSV, figures |

Chaque paramètre se surcharge sans toucher au YAML :
`python -m emo.cli cv model.temporal=transformer seeds=[0,1,2] exp_name=tf_test`.
La configuration réellement utilisée est copiée dans `runs/<exp>/config_used.yaml`.

**Temps de calcul (ordre de grandeur).** L'extraction est l'étape coûteuse : RAVDESS prend
environ 10 minutes sur GPU et environ 1 heure sur CPU. Pour CREMA-D, comptez 5 à 6 fois plus.
Pour aller vite, réglez `data.cremad_max_clips: 2000` (sous-échantillon stratifié par acteur) et
`encoders.video: resnet18`. Une fois les vecteurs extraits, la CV complète (30 runs × 3 réseaux)
prend quelques minutes, même sur CPU.

## 5. Pipeline

```
 .mp4 / .wav+.flv
   │
   ├─ audio ─ ffmpeg → 16 kHz mono → log-Mel 128 bandes (25 ms / 10 ms, recette Kaldi d'AST)
   │            └─ AST pré-entraîné (AudioSet), gelé → jetons de patchs moyennés en fréquence
   │               = 1 vecteur 768-d toutes les 100 ms
   │
   └─ vidéo ─ 5 images/s → détection du visage (OpenCV Haar) → recadrage carré + marge → 224×224
                └─ ResNet-50 ImageNet, gelé → 1 vecteur 2048-d par image
   │
   ├─ ré-échantillonnage des deux séquences sur la même grille (n_steps = 32)
   ├─ standardisation (statistiques du TRAIN seulement)
   │
   ├─ Audio seul      : proj → BiGRU (ou Transformer léger) → attention pooling → softmax
   ├─ Vidéo seule     : idem
   ├─ Fusion précoce  : [proj_a ‖ proj_v] pas à pas → un seul BiGRU → softmax   (+ modality dropout)
   └─ Fusion tardive  : p = w·p_audio + (1−w)·p_vidéo, w choisi sur la validation (NLL)
```

| Fichier | Rôle |
|---|---|
| `emo/data/index.py` | lecture des noms de fichiers RAVDESS / CREMA-D, acteur, genre, émotion |
| `emo/data/splits.py` | **découpage par acteur**, équilibré en genre, + `assert_no_leakage` à chaque run |
| `emo/preprocess/{audio,video}.py` | log-Mel ; extraction d'images, détection et recadrage du visage |
| `emo/encoders/encoders.py` | AST, wav2vec2, ResNet (différentiables pour l'interprétabilité) |
| `emo/models/temporal.py` | GRU / Transformer, pooling attentionnel, fusions |
| `emo/train.py` | AdamW, cosine, early stopping sur la NLL de validation |
| `emo/calibration.py` | temperature scaling |
| `emo/metrics.py` | UAR, F1, NLL, **ECE**, **Brier**, IC de Student, **bootstrap par acteur** |
| `emo/experiments.py` | protocoles CV par acteur et cross-corpus |
| `emo/interpret/explain.py` | **Grad-CAM** vidéo, **occlusion temps / fréquence** audio |
| `emo/report.py` | tables et figures, recalculées depuis les fichiers de prédictions |

## 6. Protocole d'évaluation

**Découpage par acteur.** Les 24 acteurs RAVDESS sont répartis en 6 folds de 4 acteurs de test
(2 F, 2 H). Pour chaque fold, 2 autres acteurs servent de validation (early stopping, température,
poids de la fusion tardive), et les 18 restants servent à l'entraînement. Chaque acteur est testé exactement
une fois par graine, et toujours par un modèle qui ne l'a jamais vu. La graine change à la fois
l'initialisation et la composition des folds. `tests/test_core.py` vérifie l'absence de fuite.

**Ablations.** Audio seul, vidéo seule, fusion précoce et fusion tardive sont entraînés sur les
mêmes splits et les mêmes graines. Les écarts sont donc appariés (`table_differences_*.csv`).

**Généralisation.** On entraîne sur RAVDESS (20 acteurs, 4 en validation) et on teste sur CREMA-D : tout
le corpus par défaut, 1 539 clips (les 91 acteurs) dans le lancement publié (`data.cremad_max_clips`).
Le changement porte à la fois sur les locuteurs, les phrases, le studio, la qualité vidéo
(FLV 480×360) et la diversité des acteurs. Option `eval.target_standardize` : adaptation de domaine non
supervisée, qui aligne les statistiques des vecteurs cible sur la source. Il faut toujours la rapporter à
côté du score sans adaptation.

**Incertitude.** On mesure l'ECE (15 bacs, confiance top-1), le score de Brier multiclasse et la NLL,
**avant et après temperature scaling**. La température est apprise sur la validation RAVDESS uniquement.
La question intéressante : une température apprise sur RAVDESS reste-t-elle valable sur CREMA-D ?
Diagrammes de fiabilité : `fig_reliability_*.png`.

**Interprétabilité.**
* Vidéo : Grad-CAM sur `layer4` du ResNet. Le gradient part du logit prédit et traverse le GRU et le
  ré-échantillonnage. Les cartes sont moyennées par émotion sur des visages alignés.
* Audio : occlusion. On masque 16 tranches de temps, puis 16 bandes Mel, et on mesure la chute de
  probabilité de la classe prédite. Cela montre quelles fréquences et quels moments comptent.
* Chaque clip est expliqué par le modèle du fold où son acteur était **en test**.

**Biais.** On compare UAR et ECE par genre. L'écart F − M a un IC par bootstrap sur les acteurs.
On calcule aussi l'UAR par acteur (`fig_actor_*.png`). Sur CREMA-D, `VideoDemographics.csv` contient
aussi l'âge et l'origine ethnique, que vous pouvez ajouter de la même façon.

**Reproductibilité et IC.** On utilise 5 graines. Les IC 95 % de Student portent sur les graines.
Les écarts entre modèles et entre genres sont estimés par un **bootstrap par acteur** : on rééchantillonne
des acteurs, pas des clips, car les clips d'un même acteur sont corrélés. Toute la chaîne est déterministe
pour une graine donnée, et les tables se recalculent sans ré-entraîner à partir de `predictions_*.csv.gz`.

## 7. Pièges connus et choix à justifier dans le rapport

* **Calm et surprised** n'existent pas dans CREMA-D. Ils sont retirés par défaut (`data.ravdess_calm: drop`).
  L'option `neutral` fusionne calm avec neutre.
* RAVDESS n'a que **2 phrases** et un fond uniforme. Les scores intra-corpus sont donc optimistes, d'où l'importance de CREMA-D.
* Neutral est **sous-représenté** dans RAVDESS (pas de version « forte »). C'est pour cela qu'on rapporte l'UAR et pas seulement l'accuracy.
* Les encodeurs sont **gelés** et pré-entraînés sur AudioSet / ImageNet, pas sur des émotions. Une variante
  naturelle est un encodeur facial spécialisé.
* La détection Haar échoue parfois (profil, flou). On réutilise alors la dernière boîte, ou un carré
  central. Le taux de détection est dans `preprocess_qc_*.csv`.
* **Volume** : CREMA-D est enregistré ~4× plus fort que RAVDESS. Sans normalisation RMS
  (`preprocess.loudness_dbfs`, activée par défaut), le modèle audio prédit « fearful » pour 92 % de CREMA-D.
* **Décalage de domaine des vecteurs gelés** : `eval.target_standardize: true` aligne les statistiques des
  vecteurs CREMA-D sur RAVDESS (sans étiquettes). Sur nos essais, l'UAR cross-corpus passe de ~20 % à ~43 %. Voir `RESULTATS.md`.
* `opencv-python` **5.x** a retiré `CascadeClassifier`. Installez 4.x (déjà fixé dans `requirements.txt`).

## 8. Variantes fournies

```bash
python -m emo.cli all --config configs/transformer.yaml   # Transformer léger au lieu du GRU
python -m emo.cli all --config configs/wav2vec2.yaml      # wav2vec 2.0 au lieu d'AST (occlusion temporelle seulement)
```

Elles partagent le cache de prétraitement. Seule l'étape `extract` est refaite si l'encodeur change.

## Références

* Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLoS ONE*, 13(5), e0196391.
* Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Trans. Affective Computing*, 5(4), 377–390.
* Gong, Y., Chung, Y.-A., & Glass, J. (2021). AST: Audio Spectrogram Transformer. *Interspeech*.
* Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
* Selvaraju, R. R. et al. (2017). Grad-CAM. *ICCV*.
