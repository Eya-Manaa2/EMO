"""Génère notebooks/emo_colab.ipynb (à relancer si on modifie les cellules ci-dessous)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Reconnaissance multimodale des émotions — lancement complet sur Colab

**Avant de commencer**
1. `Exécution > Modifier le type d'exécution > GPU (T4)`.
2. Déposez **`emo-mm.zip`** à la racine de votre Google Drive (`MyDrive/emo-mm.zip`).
3. `Exécution > Tout exécuter`. Autorisez l'accès à Drive quand Colab le demande.

**Si Colab se déconnecte**, relancez *Tout exécuter*. Le cache (visages, spectrogrammes,
vecteurs) et les résultats sont sur Drive, dans `MyDrive/emo-mm-work/`. Les étapes déjà faites
sont sautées grâce à des marqueurs `.done_<étape>`, et l'extraction reprend là où elle s'était
arrêtée. Pour forcer une étape, supprimez son marqueur.

| Étape | Durée indicative (T4) |
|---|---|
| Téléchargement RAVDESS (13 Go) + CREMA-D (~6 Go) | 20–40 min |
| Prétraitement (visages + log-Mel, 2 cœurs) | 1–2 h |
| Extraction AST + ResNet-50 | 30–60 min |
| CV par acteur (6 folds × 5 graines) + cross-corpus | 10–20 min |

Pour un premier essai rapide, mettez `CREMAD_MAX_CLIPS = 1500` et `SEEDS = [0, 1, 2]`.
"""),
code("""# ---- Réglages ----------------------------------------------------------------
MODE = "full"            # "full" = vraies données ; "smoke" = corpus synthétique (test de 3 min)
EXP = "colab"            # nom de l'expérience -> MyDrive/emo-mm-work/runs/<EXP>/
SEEDS = [0, 1, 2, 3, 4]
CREMAD_MAX_CLIPS = None  # ex. 1500 pour aller vite ; None = les 7 442 clips
AUDIO_ENCODER = "ast"    # "ast" (log-Mel) ou "wav2vec2"
VIDEO_ENCODER = "resnet50"
TEMPORAL = "gru"         # "gru" ou "transformer"
"""),
code("""import os, sys, subprocess, shutil, zipfile, json, time
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE = Path("/content/drive/MyDrive")
    WORK = DRIVE / "emo-mm-work"
    CODE = Path("/content/emo-mm")
    DATA = Path("/content/data")
else:  # exécution locale du notebook (tests)
    DRIVE = Path.cwd()
    CODE = Path(os.environ.get("EMO_CODE", Path.cwd().parent)).resolve()
    WORK = Path(os.environ.get("EMO_WORK", CODE / "nb_work")).resolve()
    DATA = WORK / "data"
WORK.mkdir(parents=True, exist_ok=True)
print("code :", CODE, "| travail :", WORK)
"""),
code("""# ---- Code du projet + dépendances --------------------------------------------
if IN_COLAB:
    z = DRIVE / "emo-mm.zip"
    assert z.exists(), "Déposez emo-mm.zip à la racine de votre Google Drive puis relancez."
    if CODE.exists():
        shutil.rmtree(CODE)
    with zipfile.ZipFile(z) as f:
        f.extractall("/content")
    subprocess.run("apt-get -qq install -y git-lfs ffmpeg > /dev/null", shell=True, check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(CODE / "requirements.txt")], check=True)
os.chdir(CODE)
import torch
print("torch", torch.__version__, "| GPU :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "AUCUN")
if MODE == "full" and not torch.cuda.is_available():
    print("ATTENTION : pas de GPU. Activez-le (Exécution > Modifier le type d'exécution) sinon l'extraction prendra des heures.")
subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], check=True)
"""),
code("""# ---- Lanceur d'étapes (marqueurs .done pour la reprise) -----------------------
CONFIG = "configs/colab.yaml" if MODE == "full" else "configs/smoke.yaml"
RUN = WORK / "runs" / EXP
OVR = [f"exp_name={EXP}", f"output_dir={WORK / 'runs'}", f"cache_dir={WORK / ('cache' if MODE == 'full' else 'cache_smoke')}",
       f"seeds={json.dumps(SEEDS)}", f"model.temporal={TEMPORAL}"]
if MODE == "full":
    OVR += [f"encoders.audio={AUDIO_ENCODER}", f"encoders.video={VIDEO_ENCODER}",
            f"data.cremad_max_clips={'null' if CREMAD_MAX_CLIPS is None else CREMAD_MAX_CLIPS}"]
else:
    OVR += [f"data.ravdess_root={DATA / 'synthetic/RAVDESS'}", f"data.cremad_root={DATA / 'synthetic/CREMA-D'}"]
env = dict(os.environ, TQDM_MININTERVAL="20", PYTHONUNBUFFERED="1")

def done(step):
    return (RUN / f".done_{step}").exists()

def run(step):
    if done(step):
        print(f"[{step}] déjà fait (supprimez {RUN / ('.done_' + step)} pour le refaire)")
        return
    t0 = time.time()
    cmd = [sys.executable, "-m", "emo.cli", step, "--config", CONFIG, *OVR]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"échec de l'étape {step}")
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / f".done_{step}").write_text(time.strftime("%F %T"))
    print(f"[{step}] terminé en {(time.time() - t0) / 60:.1f} min")

def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)
"""),
md("## 1. Données (sautées si le prétraitement est déjà sur Drive)"),
code("""need_raw = not done("preprocess")
if MODE == "smoke":
    if need_raw and not (DATA / "synthetic/RAVDESS").exists():
        sh(f"{sys.executable} -m emo.synthetic --out {DATA / 'synthetic'}")
elif need_raw:
    # RAVDESS (CC BY-NC-SA 4.0) — Zenodo, ne garde que les clips audio+vidéo de parole
    sh(f"bash scripts/download_ravdess.sh {DATA / 'RAVDESS'}")
else:
    print("prétraitement déjà sur Drive : téléchargement RAVDESS inutile")
"""),
code("""if MODE == "full" and need_raw:
    # CREMA-D (ODbL / DbCL) — GitHub + Git LFS
    try:
        sh(f"bash scripts/download_cremad.sh {DATA / 'CREMA-D'}")
    except subprocess.CalledProcessError:
        print("Échec Git LFS (quota GitHub dépassé ?). Réessayez plus tard, ou copiez AudioWAV/, VideoFlash/ "
              "et VideoDemographics.csv dans", DATA / "CREMA-D", "puis relancez cette cellule.")
        raise
"""),
md("## 2. Pipeline"),
code("""run("index")
run("preprocess")
for ds in ("ravdess", "cremad"):
    import pandas as pd
    q = RUN / f"preprocess_qc_{ds}.csv"
    if q.exists():
        q = pd.read_csv(q)
        print(ds, ": clips OK", int(q.ok.sum()), "/", len(q), "| détection de visage moyenne",
              round(q.face_rate.mean(), 3) if "face_rate" in q else "n/a")
"""),
code("""run("extract")"""),
code("""run("cv")      # RAVDESS, validation croisée par acteur"""),
code("""run("cross")   # RAVDESS -> CREMA-D"""),
code("""run("interpret")
run("report")    # toujours rapide : on peut le relancer en supprimant .done_report"""),
md("## 3. Résultats"),
code("""from IPython.display import Markdown, Image, display
rep = RUN / "report"
text = (rep / "report.md").read_text(encoding="utf-8")
display(Markdown(text.split("![")[0]))
for png in sorted(rep.glob("*.png")):
    print(png.name)
    display(Image(filename=str(png), width=900))
"""),
code("""# Archive des résultats (sans le cache) sur Drive + téléchargement
archive = shutil.make_archive(str(WORK / f"resultats_{EXP}"), "zip", root_dir=RUN,
                              base_dir=".", )
print("archive :", archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "emo_colab.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("écrit :", out)
