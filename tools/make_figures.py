"""Figuras del informe a partir de los JSON de resultados del notebook.

Uso:
    python tools/make_figures.py --run "DiT + FM=results" --out docs/figures
    python tools/make_figures.py --run "UNet + FM=runs/unet/results" \
        --run "DiT + FM=runs/dit/results" --run "DiT + FM + REPA=runs/repa/results" \
        --out docs/figures --main "DiT + FM + REPA"

Cada --run es NOMBRE=carpeta, donde la carpeta es el `results/` que escribe el notebook
(final_metrics.json, full_training.json, ablations.json, ...). La figura de curvas de KID compara
todos los runs; el resto describe el run principal (--main, por defecto el primero).

Cada figura se guarda en PNG (200 ppp) y PDF. Si a un run le falta un archivo o una clave, la
figura o el panel afectado se omite con un aviso de una linea. Tambien se escribe
`tabla_resumen.md` con una fila por run. Solo usa matplotlib y numpy.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

# ---------------------------------------------------------------------------------------------
# Estilo y colores (unico sitio donde se definen)
# ---------------------------------------------------------------------------------------------
ANCHO_COLUMNA, ANCHO_PAGINA = 3.4, 7.0      # pulgadas: una columna y ancho completo de pagina

# Paleta categorica apta para daltonismo. Se asigna en orden fijo: un color por run (segun el
# orden de --run) y uno por patron de crecimiento. Runs y patrones nunca comparten figura.
PALETA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARCADORES = ["o", "s", "^", "D", "v", "P", "X", "*"]
TINTA = "#3b3b39"          # series neutras (global, FID)
GRIS = "#8a8985"           # lineas de referencia
GRIS_CLARO = "#d4d3ce"     # barras de referencia (suelo, configuraciones no elegidas)

PATRONES = {               # clave en los JSON -> (nombre en el informe, color)
    "lepidic": ("Lepídico", PALETA[0]),
    "acinar": ("Acinar", PALETA[1]),
    "papillary": ("Papilar", PALETA[2]),
    "micropapillary": ("Micropapilar", PALETA[3]),
    "solid": ("Sólido", PALETA[4]),
}
SIGLAS = {"unet": "UNet", "dit": "DiT", "ddpm": "DDPM", "fm": "FM", "repa": "REPA"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "lines.linewidth": 1.5, "lines.markersize": 4.5,
    "legend.frameon": False, "figure.constrained_layout.use": True,
    "savefig.dpi": 200, "pdf.fonttype": 42,
})


def rejilla(ax, eje="y"):
    """Rejilla tenue solo en el eje de valores."""
    ax.grid(axis=eje)


def escala_log(eje):
    """Eje logaritmico con marcas 1-2-5 escritas como numeros corrientes (0.2 en vez de 2x10^-1)."""
    eje.set_major_locator(LogLocator(subs=(1, 2, 5)))
    eje.set_major_formatter(FuncFormatter(lambda valor, _: f"{valor:g}"))
    eje.set_minor_locator(NullLocator())


def etiquetar_barras(ax, pos, valores, formato, color="black"):
    """Escribe el valor a la derecha de cada barra horizontal (del cero, si la barra es negativa)."""
    for y, valor in zip(pos, valores):
        ax.annotate(formato.format(valor), (max(valor, 0), y), xytext=(2, 0), textcoords="offset points", va="center", color=color)


# ---------------------------------------------------------------------------------------------
# Lectura de resultados
# ---------------------------------------------------------------------------------------------
class Falta(Exception):
    """Un archivo o una clave no existe en los resultados de un run."""


class Run:
    """Resultados de un entrenamiento: los JSON de su carpeta `results/` y su color fijo."""

    def __init__(self, nombre, carpeta, color, marcador):
        self.nombre, self.color, self.marcador = nombre, color, marcador
        self.archivos = {p.stem: json.loads(p.read_text()) for p in sorted(Path(carpeta).glob("*.json"))}

    def dato(self, archivo, *claves):
        """Devuelve archivo.json[clave1][clave2]...; lanza Falta si no existe o esta vacio."""
        if archivo not in self.archivos:
            raise Falta(f"{self.nombre}: no existe {archivo}.json")
        valor = self.archivos[archivo]
        for clave in claves:
            if not isinstance(valor, dict) or clave not in valor:
                raise Falta(f"{self.nombre}: falta '{'.'.join(claves)}' en {archivo}.json")
            valor = valor[clave]
        if valor is None or valor == [] or valor == {}:
            raise Falta(f"{self.nombre}: '{'.'.join(claves)}' esta vacio en {archivo}.json")
        return valor

    def opcional(self, archivo, *claves):
        """Como dato(), pero si falta avisa y devuelve None (para paneles prescindibles)."""
        try:
            return self.dato(archivo, *claves)
        except Falta as falta:
            print(f"  [aviso] {falta}")
            return None


def nombre_config(clave):
    """'dit_fm_sin_dropout' -> 'DiT + FM (sin dropout)'."""
    partes = clave.split("_")
    siglas = " + ".join(SIGLAS[p] for p in partes if p in SIGLAS)
    resto = " ".join(p for p in partes if p not in SIGLAS)
    return f"{siglas} ({resto})" if resto else siglas


def media_movil(valores, ventana):
    """Media movil simple; devuelve solo los puntos con la ventana completa."""
    return np.convolve(valores, np.ones(ventana) / ventana, mode="valid")


# ---------------------------------------------------------------------------------------------
# Figuras: una funcion por figura; devuelven la Figure o lanzan Falta
# ---------------------------------------------------------------------------------------------
def fig_curvas_kid(runs):
    """KID de seguimiento y perdida de entrenamiento frente al paso, todos los runs."""
    curvas_kid = [(r, np.array(e, float)) for r in runs if (e := r.opcional("full_training", "evals"))]
    curvas_loss = [(r, np.array(c, float)) for r in runs if (c := r.opcional("full_training", "loss_curve"))]
    if not curvas_kid:
        raise Falta("ningun run tiene full_training.evals")

    n_paneles = 2 if curvas_loss else 1
    fig, ejes = plt.subplots(1, n_paneles, figsize=(ANCHO_PAGINA if curvas_loss else ANCHO_COLUMNA, 2.6), squeeze=False)
    ax = ejes[0, 0]
    for run, evals in curvas_kid:
        evals = evals[evals[:, 1] > 0]            # el eje es logaritmico
        ax.plot(evals[:, 0], evals[:, 1], color=run.color, marker=run.marcador, label=run.nombre)
    ax.set_yscale("log")
    escala_log(ax.yaxis)
    ax.set_xlabel("paso de entrenamiento")
    ax.set_ylabel("KID de seguimiento")
    rejilla(ax)

    if curvas_loss:
        ax = ejes[0, 1]
        for run, curva in curvas_loss:
            ventana = max(1, len(curva) // 20)    # suaviza el ruido entre lotes
            ax.plot(curva[ventana - 1:, 0], media_movil(curva[:, 1], ventana), color=run.color)
        ax.set_xlabel("paso de entrenamiento")
        ax.set_ylabel("pérdida (media móvil)")
        rejilla(ax)
    if len(runs) > 1:
        fig.legend(*ejes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=len(runs))
    return fig


def fig_piloto(run):
    """Configuraciones del piloto: FID, precision y recall, con el rango medio y la elegida."""
    piloto = run.dato("pilot_results")
    rangos = run.dato("pilot_ranking", "ranks")
    elegida = run.dato("pilot_ranking", "winner")
    configs = sorted(piloto, key=lambda c: rangos[c])              # la mejor arriba
    colores = [PALETA[0] if c == elegida else GRIS_CLARO for c in configs]
    filas = np.arange(len(configs))

    fig, ejes = plt.subplots(1, 3, figsize=(ANCHO_PAGINA, 0.5 + 0.32 * len(configs)), sharey=True)
    paneles = (("fid", "FID (menor es mejor)", "{:.1f}"), ("precision", "precisión (mayor es mejor)", "{:.2f}"),
               ("recall", "recall (mayor es mejor)", "{:.2f}"))
    for ax, (clave, etiqueta, formato) in zip(ejes, paneles):
        valores = [piloto[c][clave] for c in configs]
        ax.barh(filas, valores, height=0.65, color=colores)
        etiquetar_barras(ax, filas, valores, formato)
        ax.set_xlabel(etiqueta)
        ax.set_xlim(0, 1.2 * max(valores) or 1)       # hueco para las etiquetas
        ax.tick_params(axis="y", length=0)
        rejilla(ax, "x")
    ejes[0].set_yticks(filas, [f"{nombre_config(c)}  [rango {rangos[c]:.2f}]" for c in configs])
    ejes[0].invert_yaxis()
    ejes[0].get_yticklabels()[configs.index(elegida)].set_fontweight("bold")
    fig.legend(handles=[Patch(color=PALETA[0], label="configuración seleccionada"), Patch(color=GRIS_CLARO, label="resto")],
               loc="outside upper right", ncols=2)
    return fig


def fig_metricas_vs_suelo(run):
    """FID y KID globales y por patron junto a su suelo real-vs-real."""
    por_clase = run.dato("final_metrics", "per_class")
    filas = [("Global", TINTA, run.dato("final_metrics"), run.dato("final_metrics", "floor_real_vs_real"))]
    filas += [(*PATRONES[c], por_clase[c], por_clase[c]["floor"]) for c in PATRONES if c in por_clase]
    pos = np.arange(len(filas))

    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_PAGINA, 3.0), sharey=True)
    for ax, (clave, etiqueta, formato) in zip(ejes, (("fid", "FID", "{:.1f}"), ("kid", "KID", "{:.3f}"))):
        modelo, suelo = [f[2][clave] for f in filas], [f[3][clave] for f in filas]
        ax.barh(pos - 0.2, modelo, height=0.36, color=[f[1] for f in filas])
        ax.barh(pos + 0.2, suelo, height=0.36, color=GRIS_CLARO)
        etiquetar_barras(ax, pos - 0.2, modelo, formato)
        etiquetar_barras(ax, pos + 0.2, suelo, formato, color=GRIS)
        ax.set_xlabel(f"{etiqueta} (menor es mejor)")
        ax.margins(x=0.12)                            # hueco para las etiquetas
        ax.tick_params(axis="y", length=0)
        rejilla(ax, "x")
    ejes[0].set_yticks(pos, [f[0] for f in filas])
    ejes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=TINTA, label="sintéticos frente a reales (color = patrón)"),
                        Patch(color=GRIS_CLARO, label="suelo: reales frente a reales")],
               loc="outside upper center", ncols=2)
    return fig


def fig_guia(run):
    """Precision, recall y FID frente a la escala de guia, una linea por intervalo de guia (t_max)."""
    barrido = run.dato("guidance_sweep", "results")
    elegida = run.dato("guidance_sweep", "selected")
    # Esquema antiguo: claves "1.5" sin intervalo y `selected` un numero; equivale a t_max = 1
    # Esquema nuevo: claves "escala@t_max"; las de autoguidance ("auto1.5") se comentan en el texto, no en la figura
    puntos = [{"guidance": float(clave.split("@")[0]), "t_max": float(clave.split("@")[1]) if "@" in clave else 1.0, **fila}
              for clave, fila in barrido.items() if not clave.startswith("auto")]
    if not isinstance(elegida, dict):
        elegida = {"guidance": float(elegida), "t_max": 1.0}
    intervalos = sorted({p["t_max"] for p in puntos}, reverse=True)

    # Cada metrica en su panel con el eje x compartido (mas legible que un eje gemelo para el FID)
    paneles = (("precision", "precisión"), ("recall", "recall"), ("fid", "FID (menor es mejor)"))
    fig, ejes = plt.subplots(len(paneles), 1, figsize=(ANCHO_COLUMNA, 4.4), sharex=True)
    for ax, (clave, etiqueta) in zip(ejes, paneles):
        for i, t_max in enumerate(intervalos):
            linea = sorted((p for p in puntos if p["t_max"] == t_max), key=lambda p: p["guidance"])
            ax.plot([p["guidance"] for p in linea], [p[clave] for p in linea], color=PALETA[i], marker=MARCADORES[i],
                    label=f"$t_{{max}}$ = {t_max:g}" + (" (toda la trayectoria)" if t_max == 1 else ""))
        for p in puntos:
            if (p["guidance"], p["t_max"]) == (elegida["guidance"], elegida["t_max"]):
                ax.plot(p["guidance"], p[clave], marker="o", markersize=10, markerfacecolor="none", markeredgecolor=TINTA,
                        markeredgewidth=1.2, linestyle="none", clip_on=False, label="seleccionada")
        ax.set_ylabel(etiqueta)
        rejilla(ax)
    ejes[-1].set_xlabel("escala de guía (classifier-free guidance)")
    ejes[-1].set_xticks(sorted({p["guidance"] for p in puntos}))
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    return fig


def fig_vae_decoders(run):
    """Los decoders del VAE comparados por calidad de reconstruccion."""
    decoders = run.dato("final_metrics", "vae_floor", "decoders")
    usado = run.dato("final_metrics", "vae_floor", "decoder")
    paneles = (("psnr_mean", "PSNR (dB) ↑", "%.1f"), ("ssim_mean", "SSIM ↑", "%.3f"),
               ("fid_recon_vs_real", "FID de reconstrucción ↓", "%.1f"), ("kid_recon_vs_real", "KID de reconstrucción ↓", "%.3f"))

    fig, ejes = plt.subplots(1, len(paneles), figsize=(ANCHO_PAGINA, 2.2))
    for ax, (clave, titulo, formato) in zip(ejes, paneles):
        for i, d in enumerate(decoders.values()):
            barra = ax.bar(i, d[clave], width=0.7, color=PALETA[i])
            ax.bar_label(barra, fmt=formato, padding=2)
        ax.set_title(titulo, loc="left")
        ax.set_xticks([])
        ax.set_xlim(-0.8, len(decoders) - 0.2)
        ax.margins(y=0.15)
        rejilla(ax)
    leyenda = [Patch(color=PALETA[i], label=d["id"].split("/")[-1] + (" (usado en el modelo)" if d["id"] == usado else ""))
               for i, d in enumerate(decoders.values())]
    fig.legend(handles=leyenda, loc="outside upper center", ncols=len(leyenda))
    return fig


def fig_calidad_vs_coste(run):
    """KID frente al coste de muestreo (evaluaciones de la red e img/s) para Euler y Heun."""
    filas = run.dato("ablations", "solver").values()
    fig, (ax_nfe, ax_ips) = plt.subplots(1, 2, figsize=(ANCHO_PAGINA, 2.6), sharey=True)
    for i, (solver, nombre) in enumerate((("euler", "Euler"), ("heun", "Heun"))):
        puntos = sorted((f for f in filas if f["solver"] == solver), key=lambda f: f["network_evals"])
        if not puntos:
            continue
        kid = [p["kid"] for p in puntos]
        estilo = dict(color=PALETA[i], marker=MARCADORES[i], label=nombre)
        ax_nfe.plot([p["network_evals"] for p in puntos], kid, **estilo)
        ax_ips.plot([p["img_per_s"] for p in puntos], kid, **estilo)
    ax_nfe.set_xscale("log")
    escala_log(ax_nfe.xaxis)
    ax_nfe.set_xlabel("evaluaciones de la red por imagen")
    ax_nfe.set_ylabel("KID (menor es mejor)")
    ax_ips.set_xlabel("velocidad de muestreo (img/s)")
    rejilla(ax_nfe)
    rejilla(ax_ips)
    fig.legend(*ax_nfe.get_legend_handles_labels(), loc="outside upper center", ncols=2)
    return fig


def fig_utilidad(run):
    """Clasificador con y sin sinteticos; si existe, dosis-respuesta del micropapilar escaso."""
    util = run.dato("diagnostic_utility")
    desv = run.opcional("diagnostic_utility", "std")
    dosis = run.opcional("ablations", "rare_class", "mean_std")
    metricas = (("acc", "exactitud"), ("macro_f1", "macro-F1"), ("recall_micropapillary", "recall\nmicropapilar"))
    condiciones = (("real_only_on_real_test", "solo reales", GRIS), ("real_plus_synth_on_real_test", "reales + sintéticos", PALETA[0]))

    fig, ejes = plt.subplots(1, 2 if dosis else 1, figsize=(ANCHO_PAGINA if dosis else ANCHO_COLUMNA, 2.7), squeeze=False)
    ax = ejes[0, 0]
    pos = np.arange(len(metricas))
    for i, (cond, etiqueta, color) in enumerate(condiciones):
        ax.bar(pos + (i - 0.5) * 0.38, [util[cond][m] for m, _ in metricas], width=0.36, color=color, label=etiqueta,
               yerr=[desv[cond][m] for m, _ in metricas] if desv else None, capsize=2.5, error_kw={"linewidth": 1})
    ax.set_xticks(pos, [nombre for _, nombre in metricas])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("valor en test real (media ± σ)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    rejilla(ax)

    if dosis:
        ax = ejes[0, 1]
        clave = "recall_micropapillary"
        cantidades = sorted((d for d in dosis if d != "todos_los_reales"), key=int)
        ax.errorbar(range(len(cantidades)), [dosis[d][clave][0] for d in cantidades], yerr=[dosis[d][clave][1] for d in cantidades],
                    color=PATRONES["micropapillary"][1], marker="o", capsize=2.5, label="micropapilar real escaso + sintéticos")
        if "todos_los_reales" in dosis:
            ax.axhline(dosis["todos_los_reales"][clave][0], color=GRIS, linestyle="--", linewidth=1, label="con todos los reales")
        ax.set_xticks(range(len(cantidades)), cantidades)
        ax.set_xlabel("parches micropapilares sintéticos añadidos")
        ax.set_ylabel("recall micropapilar (test real)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0))
        rejilla(ax)
    return fig


def fig_confusion(run):
    """Matrices de confusion normalizadas por fila: test real y sinteticos."""
    fidelidad = run.dato("ablations", "label_fidelity")
    nombres = [PATRONES[c][0] for c in fidelidad["classes"]]
    paneles = (("confusion_real_test", "acc_real_test", "Test real", "patrón real"),
               ("confusion_synthetic", "acc_synthetic", "Sintéticos", "patrón pedido"))

    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_PAGINA, 3.5))
    for ax, (clave, clave_acc, titulo, etiqueta_y) in zip(ejes, paneles):
        cm = np.array(fidelidad[clave], float)
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(nombres)):
            for j in range(len(nombres)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else TINTA)
        ax.set_title(f"{titulo} (exactitud {fidelidad[clave_acc]:.2f})")
        ax.set_xticks(range(len(nombres)), nombres, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(nombres)), nombres)
        ax.set_xlabel("patrón predicho")
        ax.set_ylabel(etiqueta_y)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    return fig


def fig_profiling(run):
    """Velocidad de muestreo frente al numero de pasos y ficha de coste del modelo."""
    perfil = run.dato("final_metrics", "profile")
    muestreo = run.dato("final_metrics", "profile", "sampling")
    entorno = run.opcional("env_info") or {}
    pasos = sorted(muestreo, key=int)

    fig, (ax, ax_tabla) = plt.subplots(1, 2, figsize=(ANCHO_PAGINA, 2.4), width_ratios=(1, 1.1))
    ax.plot([int(p) for p in pasos], [muestreo[p]["img_per_s"] for p in pasos], color=PALETA[0], marker="o")
    ax.set_xticks([int(p) for p in pasos])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("pasos de muestreo")
    ax.set_ylabel("velocidad de muestreo (img/s)")
    rejilla(ax)

    gpu = entorno.get("device", "–") + (f" ({entorno['vram_gb']} GB)" if entorno.get("vram_gb") else "")
    ficha = (("GPU", gpu),
             ("Parámetros", f"{perfil['params_M']:.2f} M"),
             ("Velocidad de entrenamiento", f"{perfil['train_img_per_s']:.0f} img/s"),
             ("VRAM pico (entrenamiento)", f"{perfil['peak_vram_train_gb']:.2f} GB"),
             ("VRAM pico (muestreo)", f"{perfil['peak_vram_infer_gb']:.2f} GB"))
    ax_tabla.axis("off")
    for i, (concepto, valor) in enumerate(ficha):
        y = 0.9 - 0.18 * i
        ax_tabla.text(0.02, y, concepto, transform=ax_tabla.transAxes, va="center")
        ax_tabla.text(0.98, y, valor, transform=ax_tabla.transAxes, va="center", ha="right", fontweight="bold")
        ax_tabla.plot([0, 1], [y - 0.09, y - 0.09], transform=ax_tabla.transAxes, color=GRIS_CLARO, linewidth=0.6, clip_on=False)
    return fig


# ---------------------------------------------------------------------------------------------
# Tabla resumen
# ---------------------------------------------------------------------------------------------
COLUMNAS = (   # cabecera, formato, archivo, claves
    ("Pasos", "{:d}", "full_training", ("step",)),
    ("Minutos", "{:.0f}", "full_training", ("elapsed",)),
    ("FID", "{:.2f}", "final_metrics", ("fid",)),
    ("FID suelo", "{:.2f}", "final_metrics", ("floor_real_vs_real", "fid")),
    ("KID", "{:.4f}", "final_metrics", ("kid",)),
    ("Precisión", "{:.3f}", "final_metrics", ("precision",)),
    ("Recall", "{:.3f}", "final_metrics", ("recall",)),
    ("Ratio DCR", "{:.3f}", "final_metrics", ("dcr_ratio",)),
    ("FD patología", "{:.2f}", "final_metrics", ("fd_pathology",)),
    ("Guía", "{:.1f}", "final_metrics", ("guidance",)),
    ("Entrenamiento (img/s)", "{:.0f}", "final_metrics", ("profile", "train_img_per_s")),
    ("VRAM pico (GB)", "{:.2f}", "final_metrics", ("profile", "peak_vram_train_gb")),
)


def tabla_resumen(runs):
    """Tabla Markdown con una fila por run; las celdas sin dato llevan un guion."""
    lineas = ["| Run | " + " | ".join(c[0] for c in COLUMNAS) + " |", "|---" * (len(COLUMNAS) + 1) + "|"]
    for run in runs:
        celdas = []
        for cabecera, formato, archivo, claves in COLUMNAS:
            try:
                valor = run.dato(archivo, *claves)
                celdas.append(formato.format(valor / 60 if cabecera == "Minutos" else valor))
            except Falta:
                celdas.append("–")
        lineas.append(f"| {run.nombre} | " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


# ---------------------------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------------------------
def leer_argumentos():
    parser = argparse.ArgumentParser(description="Genera las figuras del informe a partir de los JSON de resultados.")
    parser.add_argument("--run", action="append", required=True, metavar="NOMBRE=RUTA",
                        help="nombre del run y carpeta results/ con sus JSON (repetible)")
    parser.add_argument("--out", required=True, help="carpeta de salida de las figuras")
    parser.add_argument("--main", metavar="NOMBRE", help="run del modelo entregado (por defecto, el primero)")
    args = parser.parse_args()

    if len(args.run) > len(PALETA):
        parser.error(f"como mucho {len(PALETA)} runs (un color fijo por run)")
    runs = []
    for i, texto in enumerate(args.run):
        nombre, separador, carpeta = texto.partition("=")
        if not separador or not Path(carpeta).is_dir():
            parser.error(f"--run '{texto}': se espera NOMBRE=carpeta existente")
        runs.append(Run(nombre, carpeta, PALETA[i], MARCADORES[i]))
    principal = next((r for r in runs if r.nombre == (args.main or runs[0].nombre)), None)
    if principal is None:
        parser.error(f"--main '{args.main}' no coincide con ningun --run")
    return runs, principal, Path(args.out)


def main():
    runs, principal, salida = leer_argumentos()
    salida.mkdir(parents=True, exist_ok=True)
    print(f"Runs: {', '.join(r.nombre for r in runs)} | principal: {principal.nombre}")

    figuras = {
        "fig_curvas_kid": lambda: fig_curvas_kid(runs),
        "fig_piloto": lambda: fig_piloto(principal),
        "fig_metricas_vs_suelo": lambda: fig_metricas_vs_suelo(principal),
        "fig_guia": lambda: fig_guia(principal),
        "fig_vae_decoders": lambda: fig_vae_decoders(principal),
        "fig_calidad_vs_coste": lambda: fig_calidad_vs_coste(principal),
        "fig_utilidad": lambda: fig_utilidad(principal),
        "fig_confusion": lambda: fig_confusion(principal),
        "fig_profiling": lambda: fig_profiling(principal),
    }
    escritos = []
    for nombre, crear in figuras.items():
        try:
            fig = crear()
        except Falta as falta:
            print(f"  [omitida] {nombre}: {falta}")
            continue
        for extension in ("png", "pdf"):
            fig.savefig(salida / f"{nombre}.{extension}")
            escritos.append(f"{nombre}.{extension}")
        plt.close(fig)

    (salida / "tabla_resumen.md").write_text(tabla_resumen(runs), encoding="utf-8")
    escritos.append("tabla_resumen.md")
    print(f"Archivos escritos en {salida}:")
    for archivo in escritos:
        print(f"  {archivo}")


if __name__ == "__main__":
    main()
