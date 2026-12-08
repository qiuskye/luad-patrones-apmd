"""Figura del resultado principal: recall frente a fidelidad a la etiqueta segun la forma de generar.

Cada punto es una forma de generar con el mismo modelo. Eje x: recall (2 790 sinteticos, media de las
repeticiones que haya). Eje y: fraccion de sinteticos que una sonda lineal sobre Phikon-v2 asigna al patron pedido
(media de 10 particiones por ROI, tools/analisis_utilidad.py), con la banda de lo que la misma sonda acierta en
parches reales que no ha visto. Lee solo los JSON de results/.

Uso: python tools/fig_recall_etiqueta.py [results] [docs/figures/fig_recall_vs_etiqueta.png]
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures/fig_recall_vs_etiqueta.png")


def load(p):
    p = R / p
    return json.loads(p.read_text()) if p.exists() else None


def recalls(*sources):
    """Cada fuente es (archivo, punto): punto None = evaluacion final de ese archivo."""
    out = []
    for f, k in sources:
        j = load(f)
        if j is None: continue
        r = j if k is None else j.get("points", {}).get(k)
        if r and "recall" in r: out.append(r["recall"])
    return out


FID = (load("analisis_utilidad.json") or {}).get("fidelidad", {})
POINTS = [  # etiqueta, color, fuentes del recall, conjunto en analisis_utilidad.json
    ("guía clásica 3,0", "#1f6fb4", [("final_metrics.json", None)], "guia3"),
    ("autoguidance 1,25\n(galería entregada)", "#e07b1a", [("operating_points.json", "auto1.25"), ("replica_autoguidance_mac/final_metrics.json", None)], "autoguidance"),
    ("autoguidance 1,25\n+ ruido en la etiqueta", "#c0392b",
     [("operating_points.json", "auto1.25_cads0.15"), ("replica_cads_mac/final_metrics.json", None),
      ("replica_cads_mac/operating_points.json", "auto1.25_cads0.15_s1"), ("barrido_cads_mac/operating_points.json", "auto1.25_cads0.15_s2")], "ruido_etiqueta"),
    ("autoguidance 1,25\n+ muestreo estocástico", "#2e8b57",
     [("confirmacion_sde_mac/operating_points.json", "f_auto1.25_sde"), ("confirmacion_sde_mac/operating_points.json", "f_auto1.25_sde_s2"), ("evaluacion_sde_mac/final_metrics.json", None)], "sde"),
]

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
acc_real, sd_real = FID.get("reales_test", {}).get("patron", [None, 0])
rr = (load("operating_points.json") or {}).get("real_vs_real_pr", {}).get("por_roi", {}).get("recall")
ax.axvspan(0.65, 0.9, color="#2e8b57", alpha=0.07, lw=0)
ax.axvline(0.65, color="#2e8b57", lw=1.2, ls="--"); ax.text(0.652, 0.795, "objetivo del enunciado: recall > 0,65", color="#2e8b57", fontsize=8, va="bottom")
if acc_real:
    ax.axhspan(acc_real - sd_real, acc_real + sd_real, color="#555", alpha=0.10, lw=0); ax.axhline(acc_real, color="#555", lw=1, ls=":")
    ax.text(0.505, acc_real + sd_real + 0.004, "lo que el clasificador acierta en parches reales que no ha visto", color="#555", fontsize=8)
if rr: ax.axvline(rr, color="#555", lw=1, ls=":"); ax.text(rr - 0.004, 0.805, "reales frente a reales", color="#555", fontsize=8, rotation=90, va="bottom", ha="right")
xs, ys = [], []
for name, col, src, coh in POINTS:
    rec, c = recalls(*src), FID.get(coh)
    if not rec or c is None: continue
    x, y = float(np.mean(rec)), c["patron"][0]
    if coh != "sde": xs.append(x); ys.append(y)        # la linea gris une solo los tres puntos del compromiso
    ax.errorbar(x, y, xerr=[[x - min(rec)], [max(rec) - x]] if len(rec) > 1 else None, fmt="o", ms=9, color=col, capsize=3, zorder=3)
    ax.annotate(name + (f"\n({len(rec)} repeticiones)" if len(rec) > 1 else ""), (x, y), textcoords="offset points",
                xytext=(-10, 8) if x < 0.6 else (-12, -40) if x < 0.652 else (12, 14) if coh == "sde" else (10, -30), ha="right" if x < 0.652 else "left", fontsize=8.5, color=col)
order = np.argsort(xs); ax.plot(np.array(xs)[order], np.array(ys)[order], color="#bbb", lw=1, zorder=1)
ax.set_xlim(0.50, 0.82); ax.set_ylim(0.79, 1.0); ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.0])
ax.set_xlabel("recall (variedad cubierta)  →  mejor"); ax.set_ylabel("parches con el patrón pedido  →  mejor")
ax.set_title("La guía clásica da parches más típicos que los reales, y por eso cubre menos", fontsize=10, loc="left")
fmt = lambda v, _: f"{v:.2f}".replace(".", ","); ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); OUT.parent.mkdir(parents=True, exist_ok=True); fig.savefig(OUT); print("escrito", OUT)
