"""Diagnostico de precision/recall: cuanto dependen de N y de k, que da la metrica con datos reales y que
ROIs reales quedan sin cubrir por los sinteticos.

Uso: python tools/diagnostico_recall.py <carpeta_reales> <carpeta_sinteticos> <salida.json> [cache.npz]
Las dos carpetas tienen una subcarpeta por patron. Usa los mismos rasgos que el notebook (Inception-v3 con el
preprocesado 'clean' de clean-fid) y la misma definicion de precision/recall (prdc, k vecinos, mismo N).
"""
import glob, json, os, sys
from pathlib import Path

import numpy as np
import torch
from cleanfid import fid as cfid
from prdc import compute_prdc

CLASSES = ["lepidic", "acinar", "papillary", "micropapillary", "solid"]
SEED = 1234


def roi_of(p):
    return Path(p).name.rsplit("_", 2)[0]


def features(folder, model):
    out = {}
    for c in CLASSES:
        files = sorted(glob.glob(os.path.join(folder, c, "*.png")))
        f = cfid.get_files_features(files, model, num_workers=0, batch_size=64, device=torch.device("cpu"),
                                    mode="clean", description=f"{Path(folder).name}/{c}")
        out[c] = (files, np.asarray(f, dtype=np.float64))
    return out


def mean_rgb(files):
    from PIL import Image
    return np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.float64).reshape(-1, 3).mean(0) for f in files])


def pr(real, fake, k=5):
    r = compute_prdc(real_features=real, fake_features=fake, nearest_k=k)
    return {m: float(r[m]) for m in ("precision", "recall", "density", "coverage")}


def mean_std(rows):
    return {m: [float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows]))] for m in rows[0]}


def main():
    real_dir, gen_dir, out_path = sys.argv[1:4]
    cache = sys.argv[4] if len(sys.argv) > 4 else None
    if cache and os.path.exists(cache):       # cache propia de este script (rasgos ya calculados), no un fichero externo
        z = np.load(cache, allow_pickle=True); real, gen = z["real"].item(), z["gen"].item()
    else:
        model = cfid.build_feature_extractor("clean", torch.device("cpu"), use_dataparallel=False)
        real, gen = features(real_dir, model), features(gen_dir, model)
        if cache: np.savez(cache, real=np.array(real, dtype=object), gen=np.array(gen, dtype=object))

    rfiles = sum((real[c][0] for c in CLASSES), []); fr = np.concatenate([real[c][1] for c in CLASSES])
    rlab = np.concatenate([[c] * len(real[c][0]) for c in CLASSES]); rroi = np.array([roi_of(f) for f in rfiles])
    # sinteticos con la misma mezcla de patrones que los reales (como en el notebook)
    ratio = min(len(gen[c][1]) / len(real[c][1]) for c in CLASSES)
    fg = np.concatenate([gen[c][1][:max(1, int(round(ratio * len(real[c][1]))))] for c in CLASSES])
    res = {"n_real": int(len(fr)), "n_gen_mezcla_real": int(len(fg)), "n_rois": int(len(set(rroi)))}

    # 1) real-vs-real en funcion de N: dos mitades de reales, al azar o sin compartir ROI (5 repeticiones)
    res["real_vs_real"] = {}
    for n in (279, 558, 1000, 2000, 2792, 3500):
        rows = {"parches_al_azar": [], "por_roi": []}
        for rep in range(5):
            rng = np.random.default_rng(SEED + rep)
            perm = rng.permutation(len(fr)); ia, ib = perm[:len(fr) // 2], perm[len(fr) // 2:]
            rois = sorted(set(rroi)); rng.shuffle(rois); half = set(rois[::2]); in_a = np.isin(rroi, list(half))
            for name, (a, b) in {"parches_al_azar": (ia, ib), "por_roi": (np.where(in_a)[0], np.where(~in_a)[0])}.items():
                m = min(n, len(a), len(b))
                rows[name].append({**pr(fr[rng.choice(a, m, replace=False)], fr[rng.choice(b, m, replace=False)]), "n_usado": m})
        res["real_vs_real"][str(n)] = {k: mean_std(v) for k, v in rows.items()}
        print("real-vs-real N", n, {k: {m: round(x[0], 3) for m, x in v.items()} for k, v in res["real_vs_real"][str(n)].items()}, flush=True)

    # 2) sinteticos frente a reales en funcion de N (los dos conjuntos con el mismo N) y de k
    res["gen_vs_real"] = {}
    for n in sorted({100, 279, len(fg)}):
        for k in (3, 5, 10):
            rows = []
            for rep in range(5):
                rng = np.random.default_rng(SEED + rep)
                rows.append(pr(fr[rng.choice(len(fr), n, replace=False)], fg[rng.choice(len(fg), n, replace=False)], k))
            res["gen_vs_real"][f"n{n}_k{k}"] = mean_std(rows)
            print("gen-vs-real", f"n{n}_k{k}", {m: round(x[0], 3) for m, x in res["gen_vs_real"][f"n{n}_k{k}"].items()}, flush=True)

    # 3) por patron, con el mismo numero de reales que de sinteticos, y el techo real-vs-real de ese patron
    res["por_patron"] = {}
    for c in CLASSES:
        rc, gc = real[c][1], gen[c][1]; rows, floor = [], []; croi = np.array([roi_of(f) for f in real[c][0]])
        n = min(len(rc) // 3, len(gc))                # deja margen para dos mitades de reales sin ROIs en comun
        for rep in range(5):
            rng = np.random.default_rng(SEED + rep)
            rows.append(pr(rc[rng.choice(len(rc), n, replace=False)], gc[rng.choice(len(gc), n, replace=False)]))
            rois = sorted(set(croi)); rng.shuffle(rois); in_a = np.isin(croi, rois[::2])
            a, b = np.where(in_a)[0], np.where(~in_a)[0]; m = min(n, len(a), len(b))
            floor.append(pr(rc[rng.choice(a, m, replace=False)], rc[rng.choice(b, m, replace=False)]))
        res["por_patron"][c] = {"n": int(n), "gen_vs_real": mean_std(rows), "real_vs_real": mean_std(floor)}
        print(c, n, "gen", {m: round(x[0], 3) for m, x in res["por_patron"][c]["gen_vs_real"].items()},
              "real", {m: round(x[0], 3) for m, x in res["por_patron"][c]["real_vs_real"].items()}, flush=True)

    # 4) que reales cubren los sinteticos: un real esta cubierto si cae dentro de la bola k-NN de algun sintetico
    #    (definicion de recall). Se usan todos los sinteticos del patron y todos sus reales, asi que N no es igual
    #    en los dos lados y la fraccion no es comparable con el recall de los apartados anteriores; se agrega por ROI.
    from sklearn.neighbors import NearestNeighbors
    from scipy.spatial.distance import cdist
    res["cobertura_por_roi"] = {}
    for c in CLASSES:
        files, rc = real[c]; gc = gen[c][1]
        radii = NearestNeighbors(n_neighbors=6).fit(gc).kneighbors(gc)[0][:, 5]          # radio k=5 de cada sintetico
        d = cdist(rc, gc)
        covered = (d <= radii[None, :]).any(1); rois = np.array([roi_of(f) for f in files])
        per = {r: (int(covered[rois == r].sum()), int((rois == r).sum())) for r in sorted(set(rois))}
        frac = np.array([a / b for a, b in per.values()]); size = np.array([b for _, b in per.values()])
        # color: media RGB de cada parche. Se mira si las ROIs peor cubiertas son las de tincion mas rara y si los
        # sinteticos tienen menos variedad de color que los reales (dispersion de la media RGB entre parches).
        col_r, col_g = mean_rgb(files), mean_rgb(gen[c][0])
        roi_col = np.stack([col_r[rois == r].mean(0) for r in per]); rare = np.linalg.norm((roi_col - col_r.mean(0)) / col_r.std(0), axis=1)
        res["cobertura_por_roi"][c] = {
            "fraccion_reales_cubiertos": float(covered.mean()), "n_real": int(len(rc)), "n_sint": int(len(gc)), "n_rois": int(len(per)),
            "rois_sin_ningun_parche_cubierto": int((frac == 0).sum()), "rois_cubiertas_mas_del_50": int((frac > 0.5).sum()),
            "media_por_roi": float(frac.mean()),
            "correlacion_cobertura_tamano_roi": float(np.corrcoef(frac, size)[0, 1]) if len(per) > 2 else None,
            "correlacion_cobertura_rareza_color": float(np.corrcoef(frac, rare)[0, 1]) if len(per) > 2 else None,
            "color_media_real": col_r.mean(0).round(1).tolist(), "color_media_sint": col_g.mean(0).round(1).tolist(),
            "color_dispersion_real": col_r.std(0).round(1).tolist(), "color_dispersion_sint": col_g.std(0).round(1).tolist(),
            "peores_rois": sorted(((r, a, b) for r, (a, b) in per.items() if b >= 5), key=lambda x: x[1] / x[2])[:5]}
        print("cobertura", c, {k: v for k, v in res["cobertura_por_roi"][c].items() if k != "peores_rois"}, flush=True)

    # 5) cuanto depende el suelo real-vs-real del FID del tamano de las dos partes. Se usa el solido, que es el
    #    unico patron con reales de sobra, submuestreado a los tamanos que tienen los demas patrones.
    from scipy import linalg
    def fid(a, b):
        mu1, mu2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
        covmean = linalg.sqrtm(s1.dot(s2)).real
        return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))
    sol = real["solid"][1]; res["suelo_fid_segun_n_solido"] = {}
    for na, nb in ((282, 282), (588, 588), (819, 819), (1000, 564), (1000, 1176), (1000, 1555)):
        vals = []
        for rep in range(3):
            perm = np.random.default_rng(SEED + rep).permutation(len(sol)); vals.append(fid(sol[perm[:na]], sol[perm[na:na + nb]]))
        res["suelo_fid_segun_n_solido"][f"{na}_vs_{nb}"] = [float(np.mean(vals)), float(np.std(vals))]
        print("suelo FID solido", na, "vs", nb, round(float(np.mean(vals)), 1), flush=True)

    Path(out_path).write_text(json.dumps(res, indent=2))
    print("escrito", out_path)


if __name__ == "__main__":
    main()
