# Reconnaissance multimodale des émotions dans la parole
### Fusion audio-vidéo, généralisation et calibration

On compare trois familles de modèles qui prédisent l'émotion d'une personne qui parle :
**audio seul**, **vidéo (visage) seule**, et **fusion** (précoce et tardive). L'étude porte sur la
**fiabilité** : généralisation à d'autres personnes et à un autre corpus, honnêteté de la confiance,
explications, biais, et reproductibilité.

| | |
|---|---|
| Entraînement | **RAVDESS** (24 acteurs, 12 F / 12 H), clips audio+vidéo de parole |
| Généralisation | **CREMA-D** (91 acteurs, autre studio, autres phrases) |
| Classes | 6 émotions communes : neutral, happy, sad, angry, fearful, disgust |
| Protocole | CV **par acteur** (6 folds × 5 graines) + RAVDESS → CREMA-D (5 graines) |

---

## 1. Données et licences (à lire avant de commencer)

| Corpus | Licence | Accès | Taille |
|---|---|---|---|
| RAVDESS — Livingstone & Russo, *PLoS ONE* 2018, [Zenodo 1188976](https://zenodo.org/records/1188976) | **CC BY-NC-SA 4.0** : usage non commercial, citation obligatoire, partage dans les mêmes conditions | libre, sans inscription | 24 × ~550 Mo (`Video_Speech_Actor_XX.zip`) |
| CREMA-D — Cao et al., *IEEE TAC* 2014, [GitHub](https://github.com/CheyneyComputerScience/CREMA-D) | **ODbL 1.0** (base) + **DbCL 1.0** (contenu) : citation et partage à l'identique des bases dérivées | libre, fichiers en **Git LFS** | ~6 Go (AudioWAV + VideoFlash) |

Un projet académique non commercial respecte ces deux licences. Il ne faut **pas** redistribuer les
vidéos, et il faut citer les deux articles (références en bas).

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

**Généralisation.** On entraîne sur RAVDESS (20 acteurs, 4 en validation) et on teste sur tout
CREMA-D. Le changement porte à la fois sur les locuteurs, les phrases, le studio, la qualité vidéo
(FLV 480×360) et la diversité des acteurs.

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
