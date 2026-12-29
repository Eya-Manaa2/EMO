# Rapport — real_cpu_adapt

IC 95 % : Student sur les graines (tables principales) ; bootstrap par acteur (différences et écarts de genre). UAR = rappel moyen non pondéré.

## RAVDESS → CREMA-D

| Modèle | Calib. | UAR % | Acc % | F1 macro % | NLL | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Audio seul | TS | 37.1 [35.3, 39.0] | 37.7 [36.0, 39.4] | 35.1 [33.5, 36.6] | 1.734 [1.597, 1.871] | 0.810 [0.764, 0.855] | 0.220 [0.160, 0.280] |
| Audio seul | brut | 37.1 [35.3, 39.0] | 37.7 [36.0, 39.4] | 35.1 [33.5, 36.6] | 1.979 [1.563, 2.394] | 0.861 [0.759, 0.963] | 0.281 [0.151, 0.412] |
| Vidéo seule | TS | 32.5 [31.2, 33.8] | 32.3 [30.9, 33.8] | 31.1 [29.4, 32.8] | 1.840 [1.598, 2.081] | 0.842 [0.774, 0.910] | 0.187 [0.063, 0.310] |
| Vidéo seule | brut | 32.5 [31.2, 33.8] | 32.3 [30.9, 33.8] | 31.1 [29.4, 32.8] | 1.802 [1.650, 1.954] | 0.835 [0.791, 0.879] | 0.184 [0.105, 0.263] |
| Fusion précoce | TS | 42.7 [41.4, 44.0] | 42.9 [41.5, 44.4] | 42.0 [41.1, 43.0] | 1.643 [1.490, 1.796] | 0.777 [0.735, 0.818] | 0.220 [0.149, 0.291] |
| Fusion précoce | brut | 42.7 [41.4, 44.0] | 42.9 [41.5, 44.4] | 42.0 [41.1, 43.0] | 1.954 [1.304, 2.604] | 0.825 [0.708, 0.941] | 0.267 [0.093, 0.441] |
| Fusion tardive | TS | 38.9 [37.2, 40.7] | 39.4 [37.8, 41.0] | 37.3 [35.5, 39.1] | 1.695 [1.512, 1.877] | 0.795 [0.747, 0.844] | 0.234 [0.168, 0.299] |
| Fusion tardive | brut | 38.9 [37.2, 40.7] | 39.4 [37.8, 41.0] | 37.3 [35.5, 39.1] | 1.538 [1.446, 1.631] | 0.746 [0.705, 0.788] | 0.138 [0.054, 0.222] |

### Écarts entre modèles (UAR, points)

| Comparaison | Δ UAR | IC 95 % | significatif |
|---|---|---|---|
| fusion_early − audio | +5.6 | [+3.2, +7.9] | oui |
| fusion_early − video | +10.2 | [+8.3, +12.2] | oui |
| fusion_late − audio | +1.8 | [+1.0, +2.7] | oui |
| fusion_late − video | +6.4 | [+3.9, +8.9] | oui |
| fusion_early − fusion_late | +3.8 | [+1.9, +5.6] | oui |
| audio − video | +4.6 | [+1.6, +7.5] | oui |

### Genre (UAR brute, écart F − M)

| Modèle | UAR F % | UAR M % | Écart F−M (IC 95 %) | ECE F (TS) | ECE M (TS) |
|---|---|---|---|---|---|
| Audio seul | 40.2 | 34.6 | +5.6 [+1.7, +9.5] | 0.205 | 0.234 |
| Vidéo seule | 32.2 | 32.6 | -0.4 [-5.3, +4.8] | 0.205 | 0.174 |
| Fusion précoce | 45.2 | 40.4 | +4.9 [-0.7, +10.3] | 0.202 | 0.238 |
| Fusion tardive | 41.7 | 36.6 | +5.1 [+1.2, +9.0] | 0.221 | 0.248 |

![fiabilité](fig_reliability_cross.png)

![confusions](fig_confusion_cross.png)

![acteurs](fig_actor_cross.png)
