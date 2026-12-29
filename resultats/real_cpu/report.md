# Rapport — real_cpu

IC 95 % : Student sur les graines (tables principales) ; bootstrap par acteur (différences et écarts de genre). UAR = rappel moyen non pondéré.

## RAVDESS, CV par acteur

| Modèle | Calib. | UAR % | Acc % | F1 macro % | NLL | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Audio seul | TS | 57.1 [55.0, 59.1] | 57.8 [56.3, 59.4] | 56.6 [54.5, 58.7] | 1.120 [1.091, 1.149] | 0.563 [0.553, 0.573] | 0.069 [0.047, 0.091] |
| Audio seul | brut | 57.1 [55.0, 59.1] | 57.8 [56.3, 59.4] | 56.6 [54.5, 58.7] | 1.174 [1.136, 1.212] | 0.577 [0.568, 0.586] | 0.109 [0.082, 0.136] |
| Vidéo seule | TS | 52.8 [51.3, 54.2] | 52.2 [50.5, 54.0] | 50.4 [48.2, 52.6] | 1.287 [1.252, 1.322] | 0.632 [0.617, 0.648] | 0.087 [0.071, 0.104] |
| Vidéo seule | brut | 52.8 [51.3, 54.2] | 52.2 [50.5, 54.0] | 50.4 [48.2, 52.6] | 1.294 [1.236, 1.352] | 0.632 [0.614, 0.650] | 0.082 [0.050, 0.114] |
| Fusion précoce | TS | 66.7 [64.8, 68.6] | 66.4 [64.7, 68.0] | 65.6 [63.9, 67.4] | 0.962 [0.866, 1.058] | 0.478 [0.442, 0.513] | 0.076 [0.033, 0.119] |
| Fusion précoce | brut | 66.7 [64.8, 68.6] | 66.4 [64.7, 68.0] | 65.6 [63.9, 67.4] | 1.034 [0.952, 1.117] | 0.493 [0.462, 0.525] | 0.112 [0.083, 0.141] |
| Fusion tardive | TS | 63.1 [59.8, 66.5] | 63.6 [59.8, 67.5] | 62.8 [59.0, 66.6] | 0.955 [0.897, 1.013] | 0.491 [0.456, 0.527] | 0.071 [0.044, 0.099] |
| Fusion tardive | brut | 63.1 [59.8, 66.5] | 63.6 [59.8, 67.5] | 62.8 [59.0, 66.6] | 0.982 [0.947, 1.016] | 0.499 [0.481, 0.518] | 0.083 [0.030, 0.137] |

### Écarts entre modèles (UAR, points)

| Comparaison | Δ UAR | IC 95 % | significatif |
|---|---|---|---|
| fusion_early − audio | +9.6 | [+4.4, +14.5] | oui |
| fusion_early − video | +14.0 | [+11.1, +16.9] | oui |
| fusion_late − audio | +6.0 | [+3.8, +8.1] | oui |
| fusion_late − video | +10.3 | [+6.1, +14.9] | oui |
| fusion_early − fusion_late | +3.6 | [+0.1, +7.0] | oui |
| audio − video | +4.3 | [-1.5, +10.6] | non |

### Genre (UAR brute, écart F − M)

| Modèle | UAR F % | UAR M % | Écart F−M (IC 95 %) | ECE F (TS) | ECE M (TS) |
|---|---|---|---|---|---|
| Audio seul | 57.7 | 56.4 | +1.3 [-4.5, +7.0] | 0.075 | 0.080 |
| Vidéo seule | 52.4 | 53.1 | -0.7 [-11.2, +10.8] | 0.115 | 0.078 |
| Fusion précoce | 67.5 | 65.9 | +1.6 [-7.4, +11.6] | 0.084 | 0.082 |
| Fusion tardive | 63.7 | 62.5 | +1.3 [-4.4, +6.9] | 0.081 | 0.078 |

![fiabilité](fig_reliability_cv.png)

![confusions](fig_confusion_cv.png)

![acteurs](fig_actor_cv.png)

## RAVDESS → CREMA-D

| Modèle | Calib. | UAR % | Acc % | F1 macro % | NLL | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Audio seul | TS | 22.9 [21.2, 24.5] | 23.8 [22.8, 24.8] | 14.8 [12.9, 16.7] | 2.526 [2.386, 2.667] | 1.061 [1.020, 1.102] | 0.405 [0.341, 0.470] |
| Audio seul | brut | 22.9 [21.2, 24.5] | 23.8 [22.8, 24.8] | 14.8 [12.9, 16.7] | 2.916 [2.352, 3.480] | 1.132 [0.973, 1.292] | 0.458 [0.302, 0.614] |
| Vidéo seule | TS | 18.5 [17.0, 19.9] | 18.2 [16.8, 19.7] | 9.8 [6.3, 13.3] | 1.953 [1.692, 2.214] | 0.872 [0.811, 0.932] | 0.132 [0.051, 0.213] |
| Vidéo seule | brut | 18.5 [17.0, 19.9] | 18.2 [16.8, 19.7] | 9.8 [6.3, 13.3] | 1.948 [1.697, 2.199] | 0.874 [0.816, 0.932] | 0.139 [0.053, 0.224] |
| Fusion précoce | TS | 20.1 [17.8, 22.3] | 21.3 [19.4, 23.3] | 11.2 [7.4, 14.9] | 2.778 [2.129, 3.426] | 1.138 [0.929, 1.347] | 0.470 [0.286, 0.655] |
| Fusion précoce | brut | 20.1 [17.8, 22.3] | 21.3 [19.4, 23.3] | 11.2 [7.4, 14.9] | 3.482 [1.654, 5.310] | 1.196 [0.913, 1.479] | 0.507 [0.267, 0.747] |
| Fusion tardive | TS | 22.8 [20.5, 25.1] | 23.7 [21.9, 25.4] | 14.5 [11.8, 17.2] | 2.585 [2.213, 2.957] | 1.069 [1.010, 1.128] | 0.408 [0.334, 0.483] |
| Fusion tardive | brut | 22.8 [20.5, 25.1] | 23.7 [21.9, 25.4] | 14.5 [11.8, 17.2] | 2.145 [2.016, 2.273] | 0.964 [0.910, 1.019] | 0.298 [0.208, 0.388] |

### Écarts entre modèles (UAR, points)

| Comparaison | Δ UAR | IC 95 % | significatif |
|---|---|---|---|
| fusion_early − audio | -2.8 | [-3.6, -2.0] | oui |
| fusion_early − video | +1.6 | [+0.6, +2.6] | oui |
| fusion_late − audio | -0.1 | [-0.4, +0.2] | non |
| fusion_late − video | +4.3 | [+3.1, +5.6] | oui |
| fusion_early − fusion_late | -2.8 | [-3.5, -2.0] | oui |
| audio − video | +4.4 | [+3.1, +5.8] | oui |

### Genre (UAR brute, écart F − M)

| Modèle | UAR F % | UAR M % | Écart F−M (IC 95 %) | ECE F (TS) | ECE M (TS) |
|---|---|---|---|---|---|
| Audio seul | 22.5 | 23.3 | -0.9 [-3.2, +1.5] | 0.407 | 0.405 |
| Vidéo seule | 19.6 | 17.4 | +2.2 [+0.8, +3.7] | 0.110 | 0.152 |
| Fusion précoce | 20.5 | 19.7 | +0.9 [-1.0, +2.8] | 0.468 | 0.473 |
| Fusion tardive | 22.5 | 23.2 | -0.6 [-2.9, +1.8] | 0.409 | 0.408 |

![fiabilité](fig_reliability_cross.png)

![confusions](fig_confusion_cross.png)

![acteurs](fig_actor_cross.png)

## Interprétabilité

![interpret_audio_occlusion_cremad](interpret_audio_occlusion_cremad.png)

![interpret_audio_occlusion_ravdess](interpret_audio_occlusion_ravdess.png)

![interpret_video_gradcam_cremad](interpret_video_gradcam_cremad.png)

![interpret_video_gradcam_ravdess](interpret_video_gradcam_ravdess.png)
