# Résultats sur les vraies données (lancement du 22/12/2026, CPU 4 cœurs)

**Données.** RAVDESS au complet : 24 acteurs, 1 056 clips. CREMA-D : sous-échantillon de 1 539 clips,
stratifié par acteur, qui couvre les 91 acteurs (`data.cremad_max_clips: 1500`, limite de temps CPU).
6 classes communes. **Encodeurs** AST (AudioSet) et ResNet-50 (ImageNet), gelés. **Modèle temporel** BiGRU.
**Protocole** : 5 graines. CV par acteur (6 folds), puis entraînement sur RAVDESS et test sur CREMA-D.
IC 95 % de Student sur les graines ; écarts entre modèles estimés par bootstrap sur les acteurs.
Hasard = 16,7 % d'UAR.

Configs : `configs/cpu_real.yaml` et `configs/cpu_real_adapt.yaml`.
Rapports complets dans ce dépôt : `resultats/real_cpu/` (sans adaptation) et `resultats/real_cpu_adapt/`
(avec adaptation). Quand on relance le code, ils sont régénérés dans `runs/<exp>/report/`.

## 1. Ablations, RAVDESS, CV par acteur (acteurs de test jamais vus)

| Modèle | UAR % [IC 95 %] | ECE brut | ECE après TS | Brier après TS |
|---|---|---|---|---|
| Audio seul | 57,1 [55,0 ; 59,1] | 0,109 | 0,069 | 0,563 |
| Vidéo seule | 52,8 [51,3 ; 54,2] | 0,082 | 0,087 | 0,632 |
| **Fusion précoce** | **66,7 [64,8 ; 68,6]** | 0,112 | 0,076 | 0,478 |
| Fusion tardive | 63,1 [59,8 ; 66,5] | 0,083 | 0,071 | 0,491 |

* La fusion apporte un gain net et significatif. La fusion précoce bat l'audio de +9,6 points et la
  fusion tardive de +3,6 points (IC par bootstrap acteur, voir `table_differences_cv.csv`).
* Le temperature scaling réduit l'ECE de l'audio et de la fusion précoce (T ≈ 1,2 : ces modèles sont un peu
  trop confiants). Il ne change rien pour la vidéo, déjà à peu près calibrée.

## 2. Généralisation RAVDESS → CREMA-D

| Modèle | UAR % sans adaptation | UAR % avec adaptation* | ECE (TS) sans → avec |
|---|---|---|---|
| Audio seul | 22,9 | 37,1 | 0,41 → 0,22 |
| Vidéo seule | 18,5 | 32,5 | 0,13 → 0,19 |
| Fusion précoce | 20,1 | **42,7** | 0,47 → 0,22 |
| Fusion tardive | 22,8 | 38,9 | 0,41 → 0,23 |

\* *Adaptation de domaine non supervisée* (`eval.target_standardize: true`) : on aligne la moyenne et
l'écart-type de chaque dimension des vecteurs CREMA-D sur ceux de RAVDESS. Aucune étiquette CREMA-D n'est utilisée,
mais les statistiques sont calculées sur les clips de test eux-mêmes (adaptation transductive). Le score de
transfert direct est la colonne « sans adaptation ».

* **La généralisation est le vrai point faible.** Sans adaptation, tous les modèles tombent près du hasard
  et s'écrasent sur 1 ou 2 classes (55 % des clips prédits « fearful » par l'audio, 71 % « sad » par la vidéo).
  Les vecteurs gelés encodent surtout le studio : micro, éclairage, résolution.
* Avec ce simple alignement de statistiques, l'UAR double et la fusion précoce redevient le meilleur
  modèle (+5,6 points sur l'audio, significatif).
* **La confiance n'est pas honnête hors domaine.** La température apprise sur RAVDESS ne suffit plus : ECE de
  0,2 à 0,5 sur CREMA-D contre ~0,07 sur RAVDESS. Les diagrammes de fiabilité (`fig_reliability_cross.png`)
  montrent des modèles confiants à 80–100 % avec une exactitude de 20–30 %.

## 3. Le piège du volume (résultat gardé à dessein)

Le premier passage s'est fait **sans normalisation du volume** (rapport non inclus dans ce dépôt). CREMA-D est enregistré environ 4× plus fort
que RAVDESS, et le modèle audio prédisait alors « fearful » pour **92 %** des clips CREMA-D, avec 84 % de
confiance moyenne. Le modèle avait appris le volume comme indice d'émotion. La normalisation RMS à −23 dBFS
(`preprocess.loudness_dbfs`) est maintenant activée par défaut.

## 4. Biais (genre)

* RAVDESS (CV) : aucun écart de genre significatif. Pour l'audio, F − M vaut +1,3 points [−4,5 ; +7,0],
  et tous les IC contiennent 0. En revanche, l'UAR par acteur varie fortement (`fig_actor_cv.png`) :
  le « biais acteur » domine le biais genre. *Remarque :* sans normalisation du volume, l'écart audio était
  de +7,2 points [+0,4 ; +14,3]. Le prétraitement peut donc créer ou effacer un biais apparent.
* CREMA-D adapté : un écart apparaît pour l'audio, à +5,6 points [+1,7 ; +9,5] en faveur des femmes, ainsi que
  pour la fusion tardive (+5,1 [+1,2 ; +9,0]). Le biais se révèle donc hors domaine.

## 5. Interprétabilité (24 clips par corpus, soit 4 par émotion)

* Grad-CAM vidéo (`interpret_video_gradcam_*.png`) : l'attention va surtout à la bouche et au bas du visage,
  parfois aux yeux et aux sourcils. Elle déborde aussi sur les bords et les cheveux, signe que
  ResNet-ImageNet capte aussi du contexte.
* Occlusion audio (`interpret_audio_occlusion_*.png`) : sur RAVDESS, les très basses fréquences (< 300 Hz,
  hauteur de voix) pèsent le plus pour neutral et disgust, et la fin de l'énoncé pour fearful. **Sur CREMA-D,
  les bandes importantes ne sont pas les mêmes** (2–5 kHz pour sad, 0,6 kHz pour happy). C'est cohérent avec
  la mauvaise généralisation : le modèle s'appuie sur des indices propres au corpus.
* Avec 4 clips par émotion, ce sont des tendances à confirmer, pas des preuves.

## Limites de ce lancement

* CREMA-D a été sous-échantillonné à 1 539 clips sur 7 442. Le notebook Colab fait le jeu complet.
* Les encodeurs gelés ne sont pas spécialisés « émotion ». Un encodeur facial dédié et un fine-tuning
  partiel sont des pistes naturelles.
* L'adaptation utilise les statistiques de tout CREMA-D. C'est légitime (non supervisé), mais il faut le
  dire dans le rapport.
