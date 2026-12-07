"""Coherencia de etiqueta de una carpeta de sinteticos: que fraccion asigna al patron pedido una sonda lineal
sobre Phikon-v2 entrenada solo con parches reales (train y test reales separados por ROI).

Sirve para comprobar un punto de muestreo nuevo (por ejemplo con CADS, que mete ruido en la etiqueta) sin
repetir todas las ablaciones del notebook.

Uso: python tools/coherencia_etiqueta.py <carpeta_reales> <carpeta_sinteticos> <salida.json> [cache_reales.npz] [max_por_patron]
"""
import glob, json, os, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from transformers import AutoImageProcessor, AutoModel

CLASSES = ["lepidic", "acinar", "papillary", "micropapillary", "solid"]
SEED = 1234
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def roi_of(p):
    return Path(p).name.rsplit("_", 2)[0]


@torch.no_grad()
def embed(files, proc, model):
    out = []
    for i in range(0, len(files), 32):
        x = proc(images=[Image.open(f).convert("RGB") for f in files[i:i + 32]], return_tensors="pt").to(DEV)
        out.append(model(**x).last_hidden_state[:, 0].float().cpu().numpy())
        print(f"\r{i + 32}/{len(files)}", end="", flush=True)
    print(); return np.concatenate(out)


def main():
    real_dir, gen_dir, out_path = sys.argv[1:4]
    cache = sys.argv[4] if len(sys.argv) > 4 else None
    cap = int(sys.argv[5]) if len(sys.argv) > 5 else None
    proc = AutoImageProcessor.from_pretrained("owkin/phikon-v2"); model = AutoModel.from_pretrained("owkin/phikon-v2").to(DEV).eval()
    rfiles = sum((sorted(glob.glob(os.path.join(real_dir, c, "*.png"))) for c in CLASSES), [])
    ry = np.array([CLASSES.index(Path(f).parent.name) for f in rfiles])
    if cache and os.path.exists(cache): rx = np.load(cache)["x"]
    else:
        rx = embed(rfiles, proc, model)
        if cache: np.savez(cache, x=rx)
    rois = np.array([roi_of(f) for f in rfiles]); uniq = sorted(set(rois)); np.random.default_rng(SEED).shuffle(uniq)
    test = np.isin(rois, uniq[: len(uniq) // 4])
    mu, sd = rx[~test].mean(0), rx[~test].std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=0.1).fit((rx[~test] - mu) / sd, ry[~test])
    res = {"encoder": "owkin/phikon-v2", "n_train_real": int((~test).sum()), "n_test_real": int(test.sum()),
           "acc_real_test": float(clf.score((rx[test] - mu) / sd, ry[test])), "por_patron": {}}
    rpred = clf.predict((rx[test] - mu) / sd)      # referencia: cuanto acierta la sonda en reales que no ha visto
    res["acc_real_test_por_patron"] = {c: float((rpred[ry[test] == i] == i).mean()) for i, c in enumerate(CLASSES)}
    hits = tot = 0
    for ci, c in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(gen_dir, c, "*.png")))[:cap]
        pred = clf.predict((embed(files, proc, model) - mu) / sd)
        res["por_patron"][c] = {"n": len(files), "acierto": float((pred == ci).mean()),
                                "asignado_a": {CLASSES[j]: int((pred == j).sum()) for j in range(len(CLASSES))}}
        hits += int((pred == ci).sum()); tot += len(files)
        print(c, res["por_patron"][c], flush=True)
    res["acc_sinteticos"] = hits / tot
    Path(out_path).write_text(json.dumps(res, indent=2)); print("acc reales test", round(res["acc_real_test"], 3), "| sinteticos", round(res["acc_sinteticos"], 3))


if __name__ == "__main__":
    main()
