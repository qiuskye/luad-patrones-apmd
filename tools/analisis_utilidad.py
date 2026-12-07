"""Tres analisis sobre conjuntos de sinteticos generados de formas distintas con el mismo modelo, todos con
rasgos de Phikon-v2 (token CLS) y una sonda lineal, que se entrena en segundos y permite muchas particiones:

1. Fidelidad a la etiqueta por patron y por GRADO (lepidico = 1; acinar y papilar = 2; micropapilar y solido = 3),
   con la matriz de confusion, junto a lo que la misma sonda hace con reales de ROIs que no ha visto.
2. Utilidad: exactitud, F1 macro y recall de micropapilar en test real (particion por ROI) al anadir sinteticos de
   cada conjunto al entrenamiento, con todos los reales y con solo el 10 % del micropapilar real.
3. De donde sale el recall: fraccion de reales cubiertos por cada conjunto (vecinos k = 5 en el espacio de Phikon,
   mismo numero de sinteticos por patron), separando los reales en tipicos, intermedios y dudosos segun la
   confianza de la sonda (predicha fuera de la particion de entrenamiento).

Uso: python tools/analisis_utilidad.py <reales> <salida.json> <cache_dir> nombre=carpeta [nombre=carpeta ...]
Cada carpeta tiene una subcarpeta por patron. El generador vio todos los reales, tambien los de test: las mejoras
absolutas son optimistas, pero la comparacion entre conjuntos es justa porque les afecta por igual.
"""
import glob, json, os, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from transformers import AutoImageProcessor, AutoModel

CLASSES = ["lepidic", "acinar", "papillary", "micropapillary", "solid"]
GRADE = np.array([1, 2, 2, 3, 3])
SEED, N_SPLITS, MAX_PER_CLASS = 1234, 10, 500
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
_enc = {}


def roi_of(p):
    return Path(p).name.rsplit("_", 2)[0]


@torch.no_grad()
def embed(files):
    if not _enc:
        _enc["p"] = AutoImageProcessor.from_pretrained("owkin/phikon-v2"); _enc["m"] = AutoModel.from_pretrained("owkin/phikon-v2").to(DEV).eval()
    out = []
    for i in range(0, len(files), 32):
        x = _enc["p"](images=[Image.open(f).convert("RGB") for f in files[i:i + 32]], return_tensors="pt").to(DEV)
        out.append(_enc["m"](**x).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def load_set(folder, cache, cap=None):
    files = sum((sorted(glob.glob(os.path.join(folder, c, "*.png")))[:cap] for c in CLASSES), [])
    y = np.array([CLASSES.index(Path(f).parent.name) for f in files])
    if os.path.exists(cache) and len(np.load(cache)["x"]) == len(files): x = np.load(cache)["x"]
    else:
        print("rasgos de", folder, len(files), flush=True); x = embed(files); np.savez(cache, x=x)
    return files, x, y


def fit(x, y):
    mu, sd = x.mean(0), x.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=0.1).fit((x - mu) / sd, y)
    return lambda q: clf.predict_proba((q - mu) / sd)


def ms(v):
    return [float(np.mean(v)), float(np.std(v))]


def main():
    real_dir, out_path, cache_dir = sys.argv[1:4]
    sets = dict(a.split("=", 1) for a in sys.argv[4:]); os.makedirs(cache_dir, exist_ok=True)
    rfiles, rx, ry = load_set(real_dir, os.path.join(cache_dir, "reales.npz"))
    rois = np.array([roi_of(f) for f in rfiles]); uniq = sorted(set(rois))
    syn = {n: load_set(d, os.path.join(cache_dir, f"sint_{n}.npz"), MAX_PER_CLASS)[1:] for n, d in sets.items()}
    res = {"encoder": "owkin/phikon-v2", "n_real": len(rx), "particiones": N_SPLITS, "conjuntos": {n: int(len(v[0])) for n, v in syn.items()}}

    splits = []
    for s in range(N_SPLITS):
        u = list(uniq); np.random.default_rng(SEED + s).shuffle(u); splits.append(np.isin(rois, u[: len(u) // 4]))

    # 1) fidelidad a la etiqueta, por patron y por grado
    acc = {n: {"patron": [], "grado": [], "por_patron": [], "conf": []} for n in ["reales_test", *syn]}
    conf_real = np.zeros(len(rx)); conf_n = np.zeros(len(rx))          # confianza de la sonda en la clase verdadera, fuera de train
    for test in splits:
        proba = fit(rx[~test], ry[~test])
        pr = proba(rx[test]); conf_real[test] += pr[np.arange(test.sum()), ry[test]]; conf_n[test] += 1
        for n, (x, y) in [("reales_test", (rx[test], ry[test])), *syn.items()]:
            p = proba(x).argmax(1)
            acc[n]["patron"].append((p == y).mean()); acc[n]["grado"].append((GRADE[p] == GRADE[y]).mean())
            acc[n]["por_patron"].append([(p[y == i] == i).mean() for i in range(5)])
            acc[n]["conf"].append([[float(((p == j) & (y == i)).sum() / max((y == i).sum(), 1)) for j in range(5)] for i in range(5)])
    res["fidelidad"] = {n: {"patron": ms(v["patron"]), "grado": ms(v["grado"]),
                            "por_patron": dict(zip(CLASSES, np.mean(v["por_patron"], 0).round(4).tolist())),
                            "confusion_filas_pedido": np.mean(v["conf"], 0).round(4).tolist()} for n, v in acc.items()}
    for n, v in res["fidelidad"].items(): print("fidelidad", n, "patron", round(v["patron"][0], 3), "grado", round(v["grado"][0], 3), v["por_patron"], flush=True)

    # 2) utilidad como aumento de datos
    def run(test, x_extra=None, y_extra=None, scarce=False, rng=None):
        tr = ~test
        if scarce:                                  # solo el 10 % del micropapilar real de entrenamiento
            mp = np.where(tr & (ry == 3))[0]; drop = rng.permutation(mp)[max(1, len(mp) // 10):]; tr = tr.copy(); tr[drop] = False
        x, y = rx[tr], ry[tr]
        if x_extra is not None: x, y = np.concatenate([x, x_extra]), np.concatenate([y, y_extra])
        p = fit(x, y)(rx[test]).argmax(1); t = ry[test]
        return [(p == t).mean(), f1_score(t, p, average="macro"), (p[t == 3] == 3).mean()]
    util = {}
    for scarce in (False, True):
        arms = {"solo_reales": []}
        for s, test in enumerate(splits):
            rng = np.random.default_rng(SEED + 100 + s); arms["solo_reales"].append(run(test, scarce=scarce, rng=np.random.default_rng(SEED + 100 + s)))
            for n, (x, y) in syn.items():
                for dose in (200, MAX_PER_CLASS):
                    idx = np.concatenate([np.where(y == i)[0][:dose] for i in (range(5) if not scarce else [3])])
                    if dose > 200 and len(idx) <= (200 * (5 if not scarce else 1)): continue
                    arms.setdefault(f"{n}_{dose}", []).append(run(test, x[idx], y[idx], scarce=scarce, rng=np.random.default_rng(SEED + 100 + s)))
        base = np.array(arms["solo_reales"]); key = "micropapilar_escaso" if scarce else "todos_los_reales"; util[key] = {}
        for a, v in arms.items():
            v = np.array(v); d = v - base[: len(v)]
            util[key][a] = {"exactitud": ms(v[:, 0]), "f1_macro": ms(v[:, 1]), "recall_micropapilar": ms(v[:, 2]),
                            "delta_f1_macro": ms(d[:, 1]), "delta_recall_micropapilar": ms(d[:, 2]),
                            "particiones_con_mejora_f1": int((d[:, 1] > 0).sum()), "n": int(len(v)),
                            "f1_por_particion": v[:, 1].round(4).tolist(), "recall_micropapilar_por_particion": v[:, 2].round(4).tolist()}
            print(key, a, "acc", round(v[:, 0].mean(), 4), "F1", round(v[:, 1].mean(), 4), "rec_mp", round(v[:, 2].mean(), 4),
                  "dF1", round(d[:, 1].mean(), 4), "+-", round(d[:, 1].std(), 4), "mejora en", int((d[:, 1] > 0).sum()), "/", len(v), flush=True)
    res["utilidad"] = util

    # 3) que reales cubre cada conjunto, segun lo tipico que es cada real
    conf_real = conf_real / np.maximum(conf_n, 1); seen = conf_n > 0
    res["cobertura"] = {"nota": "tercios de confianza de la sonda en la clase verdadera, por patron; 200 sinteticos por patron"}
    for n, (x, y) in syn.items():
        cov = np.zeros(len(rx), bool)
        for i in range(5):
            g = x[y == i][:200]; r = np.where(ry == i)[0]
            radii = NearestNeighbors(n_neighbors=6).fit(g).kneighbors(g)[0][:, 5]
            d, idx = NearestNeighbors(n_neighbors=len(g)).fit(g).kneighbors(rx[r])       # distancias a todos los sinteticos del patron
            cov[r] = (d <= radii[idx]).any(1)
        out = {"todos": float(cov[seen].mean())}
        for name, lo, hi in (("dudosos", 0, 1 / 3), ("intermedios", 1 / 3, 2 / 3), ("tipicos", 2 / 3, 1.0001)):
            m = np.zeros(len(rx), bool)
            for i in range(5):
                r = np.where((ry == i) & seen)[0]; q = np.quantile(conf_real[r], [lo, min(hi, 1.0)])
                m[r[(conf_real[r] >= q[0]) & ((conf_real[r] < q[1]) if hi < 1 else True)]] = True
            out[name] = float(cov[m].mean())
        out["por_patron"] = {c: float(cov[(ry == i) & seen].mean()) for i, c in enumerate(CLASSES)}
        res["cobertura"][n] = out; print("cobertura", n, {k: (round(v, 3) if not isinstance(v, dict) else {a: round(b, 3) for a, b in v.items()}) for k, v in out.items()}, flush=True)

    Path(out_path).write_text(json.dumps(res, indent=2)); print("escrito", out_path)


if __name__ == "__main__":
    main()
