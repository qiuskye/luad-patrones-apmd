"""Genera el notebook LUAD_generative_patches.ipynb a partir de celdas definidas aqui.

Convencion exigida por la entrega: una unica celda de texto al inicio y despues solo celdas
de codigo (sin magics de IPython), de forma que el notebook se pueda convertir a .py sin cambios.
"""
import argparse, ast, re, sys
import nbformat as nbf
from pathlib import Path

MD = r"""# Generación condicional de parches histológicos de LUAD (dataset ANORAK)

**Asignatura:** Aceleradores (APMD) · **Autora:** Anayang Rincón · **Entorno:** GPU T4 de 16 GB (Kaggle o Google Colab)

Este notebook hace de principio a fin la generación de parches H&E de 256×256 px (≈ 0,45 µm/px) para los cinco
patrones de crecimiento del adenocarcinoma pulmonar (lepídico, acinar, papilar, micropapilar y sólido), con el
objetivo de rebalancear conjuntos de datos en los que los patrones de alto grado son escasos.

**Pipeline**

1. Configuración reproducible: semilla fija, versiones registradas y checkpoints retomables.
2. Extracción de parches *puros* a partir de las 731 regiones anotadas de ANORAK (máscaras `.mat` con la clase por píxel): pureza ≥ 90 % medida sobre los píxeles de tumor, ≥ 30 % de tumor por parche, cribriforme excluido y control de calidad (tejido, desenfoque). Paso de 128 px solo para el micropapilar, que es ~1 % de los píxeles.
3. Compresión al espacio latente con el VAE de Stable Diffusion (congelado, factor 8 → 32×32×4) en las ocho simetrías de cada parche, y medición del *suelo* de reconstrucción con dos decoders (el original y uno afinado en patología); se usa el de menor KID.
4. Piloto 2×2 a igual tiempo de GPU, {UNet, DiT} × {DDPM, flow matching}, con selección por ranking agregado (`RUN_PILOT`). En nuestras ejecuciones gana la **UNet con flow matching**, que es el modelo entregado y el valor por defecto de `CFG["MODEL"]`.
5. Entrenamiento largo con precisión mixta (FP16), acumulación de gradiente, EMA, classifier-free guidance, KID de seguimiento y checkpoints retomables. Opcional: alineación REPA del DiT con Phikon-v2 (`REPA`).
6. Barrido de la guía (escala, intervalo y autoguidance), generación de 1 000 parches por patrón para las métricas y galería de 200 por patrón. La evaluación final y la galería usan el punto entregado, `CFG["FINAL_POINT"]`: autoguidance 1,25 con integrador estocástico (el único que cumple los cuatro objetivos); con `None` se usa el que elija el barrido. Métricas: FID y KID global y por patrón con su suelo real-vs-real, distancia de Fréchet con Phikon-v2, precision/recall de manifold, DCR relativo y *profiling* (img/s, VRAM pico).
7. Utilidad diagnóstica con un clasificador entrenado con y sin sintéticos, separando por ROI (`RUN_UTILITY`), y ablaciones (`RUN_ABLATIONS`): calidad frente a coste de muestreo, memorización, micropapilar escaso, coherencia de etiqueta y sonda lineal.

**Uso.** En Kaggle, añadir `trainset.zip` como dataset y ejecutar todo; en Colab, subirlo a Drive y ajustar `CFG["DATA_PATH"]`. Si la sesión se corta, volver a ejecutar: el notebook retoma desde el último checkpoint. `CFG["SMOKE_TEST"] = True` recorre todo el flujo con datos sintéticos en minutos (sirve para validar el código en CPU). Las variantes de los experimentos se generan con `python tools/make_notebook.py --set CLAVE=VALOR` (ver README).

**Referencias principales.** Ho et al. 2020 (DDPM); Lipman et al. 2023 (flow matching); Liu et al. 2023 (rectified flow); Peebles & Xie 2023 (DiT); Esser et al. 2024 (SD3, logit-normal); Yu et al. 2025 (REPA); Kynkäänniemi et al. 2024 (intervalo de guía); Karras et al. 2024 (autoguidance); Rombach et al. 2022 (LDM); Kynkäänniemi et al. 2019 (precision/recall); Parmar et al. 2022 (clean-fid); Pan et al. 2024 (ANORAK, Nature Cancer).
"""

_ap = argparse.ArgumentParser(description="Genera el notebook. Con --set se escribe una variante con otros valores de CFG.")
_ap.add_argument("--set", action="append", default=[], metavar="CLAVE=VALOR", help="p. ej. --set REPA=True --set RUN_PILOT=False")
_ap.add_argument("--out", default=None, help="ruta del .ipynb (por defecto LUAD_generative_patches.ipynb)")
ARGS = _ap.parse_args()
OVERRIDES = {}
for _kv in ARGS.set:
    _k, _, _v = _kv.partition("=")
    try:
        OVERRIDES[_k] = ast.literal_eval(_v)
    except (ValueError, SyntaxError):
        sys.exit(f"--set {_kv}: el valor tiene que ser un literal de Python (las cadenas con comillas: --set \"MODEL='dit'\")")

CELLS = []

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 0. CONFIGURACION GLOBAL
# =============================================================================================
# Todo el comportamiento del notebook se controla desde este diccionario. No hay valores
# "magicos" repartidos por el codigo: cualquier cambio de experimento se hace aqui.
import os, sys, json, time, math, random, shutil, subprocess, zipfile, glob, platform, copy
# Asignador CUDA con segmentos expandibles: evita la fragmentacion que en una T4 deja GB reservados pero inutilizables.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path

CFG = {
    # --- Reproducibilidad -------------------------------------------------------------------
    "SEED": 1234,
    # --- Modo de prueba rapido (datos sinteticos, modelos minusculos). Validar el flujo. -----
    "SMOKE_TEST": False,
    # --- Datos --------------------------------------------------------------------------------
    # Ruta al zip de ANORAK (trainset.zip) o a una carpeta ya descomprimida. Puede estar en
    # Google Drive. Si es None se busca automaticamente un .zip dentro de OUTPUT_DIR/data.
    "DATA_PATH": None,
    "WORK_DIR": "/content/work",                  # disco local de Colab (rapido, efimero)
    "OUTPUT_DIR": "/content/drive/MyDrive/APMD_LUAD_gen",  # persistente (Drive)
    "PATCH": 256,                                 # tamano de parche (px)
    "STRIDE": 256,                                # paso de la ventana (256 = sin solape)
    "STRIDE_RARE": 128,                           # paso mas denso (solape 50%) solo para RARE_CLASSES
    "RARE_CLASSES": ["micropapillary"],           # la clase escasa: ~1% de los parches puros de 448 px en Perez-Herrera et al. 2026 (clasificacion sobre ANORAK)
    # ANORAK nativo esta a ~0.45 um/px (TRACERx a 0.228 um/px, x20); el enunciado habla de 0.50 um/px.
    # Si SOURCE_MPP y TARGET_MPP son ambos no nulos, las ROIs se reescalan por SOURCE_MPP/TARGET_MPP.
    "SOURCE_MPP": None,
    "TARGET_MPP": 0.50,
    # Criterio de parche "puro" (analisis sobre las 731 ROIs de ANORAK): los patrones glandulares
    # (acinar, lepidico, papilar) llevan estroma intercalado etiquetado como 0 "otros" (66% de los
    # pixeles), asi que la pureza se mide SOLO sobre los pixeles de tumor y se exige ademas una
    # fraccion minima de tumor en el parche. Con pureza sobre todos los pixeles apenas salen parches.
    "MIN_TUMOR_PURITY": 0.90,                     # fraccion del tumor del parche que es del patron dominante
    "MIN_TUMOR_FRACTION": 0.30,                   # fraccion minima de pixeles de tumor (cualquier patron)
    "EXCLUDED_IDS": [1],                          # cribriforme: no es una de las 5 clases
    "MAX_EXCLUDED_FRACTION": 0.05,                # fraccion maxima de pixeles de ids excluidos
    "MIN_TISSUE": 0.60,                           # fraccion minima de pixeles de tejido
    "MIN_LAPLACIAN_VAR": 15.0,                    # umbral anti-desenfoque
    "MAX_PATCHES_PER_CLASS": 4000,                # limite para acotar tiempo de encoding
    # Mapa id-de-mascara -> patron. Por defecto el esquema oficial de ANORAK (Zenodo 10016027):
    # 0 otros, 1 cribriforme, 2 micropapilar, 3 solido, 4 papilar, 5 acinar, 6 lepidico.
    # El cribriforme (1) se excluye porque el enunciado trabaja con cinco patrones.
    "MASK_TO_CLASS": {6: "lepidic", 5: "acinar", 4: "papillary", 2: "micropapillary", 3: "solid"},
    "CLASSES": ["lepidic", "acinar", "papillary", "micropapillary", "solid"],
    # --- VAE y latentes -----------------------------------------------------------------------
    "VAE_ID": "stabilityai/sd-vae-ft-mse",
    # Decoder alternativo afinado en patologia (mismo encoder, latentes compatibles). None = decoder
    # del VAE_ID. Sobre recortes reales de ANORAK el decoder base suaviza la textura (energia de alta
    # frecuencia 0.062 frente a 0.080 del tejido real) y el de patologia la conserva (0.080). No se
    # impone: se mide el suelo de reconstruccion de los dos y se usa el de menor KID (seccion 7).
    "VAE_DECODER_ID": "StonyBrook-CVLab/sd-vae-ft-ema-path",
    "N_DIHEDRAL_AUG": 8,                          # 8 = grupo diedral completo (flips+rot90)
    "VAE_BATCH": 32,
    # --- Experimento por defecto: UNet + flow matching (ganadora del piloto y modelo entregado). ---
    "MODEL": "unet",                              # "dit" | "unet"
    "OBJECTIVE": "fm",                            # "fm" (flow matching) | "ddpm"
    "RUN_PILOT": True,                            # True: piloto 2x2 y seleccion por ranking (seccion 8)
    # REPA (Yu et al. 2025): ademas de la perdida de flow matching, una capa intermedia del DiT se alinea
    # (similitud coseno) con los tokens de un encoder preentrenado sobre la imagen limpia. Aqui el encoder es
    # un modelo fundacional de patologia. Proyector convolucional y normalizacion espacial del objetivo como
    # en iREPA (Singh et al. 2025). Solo afecta al entrenamiento completo del DiT; el muestreo no cambia.
    "REPA": False,
    "REPA_ENCODER": "owkin/phikon-v2",            # ViT-L/16: con 256 px da 16x16 tokens, la misma rejilla que el DiT
    "REPA_LAYER": 4,                              # bloque del DiT que se alinea (de 12)
    "REPA_LAMBDA": 0.5,
    "REPA_GAMMA": 0.7,
    "RUN_ABLATIONS": False,                       # True: experimentos adicionales sobre el modelo ya entrenado (seccion 13)
    # Carpeta APMD_LUAD_gen de una ejecucion anterior. Se copia a OUTPUT_DIR antes de empezar: el entrenamiento
    # se da por hecho y solo se rehace la evaluacion. "auto" la busca en /kaggle/input (salida de otro kernel).
    "PREV_OUTPUT": None,
    "ABL_SOLVERS": (("euler", 5), ("euler", 10), ("euler", 20), ("euler", 50), ("heun", 5), ("heun", 10), ("heun", 25)),
    "ABL_SAMPLES_PER_CLASS": 100,
    "ABL_RARE_KEEP": 0.10,                        # fraccion de micropapilares reales que se conserva al simular escasez
    "ABL_SYNTH_DOSES": (0, 50, 200, 800),         # micropapilares sinteticos anadidos
    "ABL_SEEDS": 3,
    "RUN_UTILITY": True,                          # True: clasificador de utilidad diagnostica (seccion 12)
    # --- Modelos (UNet de 42,9 M y DiT de 35,2 M de parametros) ------------------------------
    "UNET": {"block_out_channels": (128, 256, 384), "layers_per_block": 2,
             "down": ("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
             "up": ("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"), "attention_head_dim": 8},
    "DIT": {"num_layers": 12, "num_attention_heads": 6, "attention_head_dim": 64, "patch_size": 2},
    # --- Entrenamiento ------------------------------------------------------------------------
    "BATCH": 64,
    "GRAD_ACCUM": 1,                              # batch efectivo = BATCH * GRAD_ACCUM
    "LR": 2e-4,                                   # DiT-S de 25-35M: 1e-4..2e-4 con warmup (DiT, SD3, dit-from-scratch)
    "ADAM_BETAS": (0.9, 0.99),                    # beta2=0.99 acelera el arranque (EDM2, LightningDiT)
    "WEIGHT_DECAY": 0.0,                          # DiT/SiT/REPA entrenan sin weight decay
    "WARMUP_STEPS": 500,
    "LR_DECAY_START": None,                       # paso desde el que el LR baja en coseno hasta LR_MIN (None = LR constante)
    "LR_MIN": 2e-5,
    "EMA_DECAY": 0.9999,                          # valor de DiT/SD para runs de >50k pasos; el warmup de la EMA cubre el piloto corto
    "EVAL_EVERY_STEPS": 3000,                     # KID rapido durante el entrenamiento; se conserva el mejor EMA
    "EVAL_SAMPLES_PER_CLASS": 40,
    "EVAL_NFE": 20,
    # El DiT de diffusers lleva en CADA bloque su propio embedding de clase con un dropout de etiqueta del 10 %
    # (LabelEmbedding dentro de AdaLayerNormZero), independiente entre bloques y con otro indice nulo. Sumado al
    # CFG_DROPOUT de abajo, solo ~1 de cada 4 muestras se entrena con la etiqueta intacta en todos los bloques.
    # False lo desactiva y deja un unico dropout de etiqueta, el de CFG_DROPOUT. True reproduce las ejecuciones previas.
    "DIT_BLOCK_LABEL_DROPOUT": False,
    "CFG_DROPOUT": 0.10,                          # prob. de anular la etiqueta (classifier-free guidance)
    "GUIDANCE_SCALE": 1.5,                        # guia usada en el piloto y en el KID de seguimiento
    # La guia intercambia precision por recall. La escala final no se fija a mano: se barre con el modelo
    # ya entrenado y se elige por el ranking agregado del enunciado (FID, precision, recall, DCR).
    "GUIDANCE_SWEEP": (1.0, 1.5, 2.0, 3.0),
    # Intervalo de guia (Kynkaanniemi et al. 2024): la guia solo se aplica cuando t <= t_max (t = 1 es ruido puro).
    # Con mucho ruido la guia recorta la diversidad; quitarla ahi recupera recall y ademas ahorra evaluaciones de red.
    # 1.0 = guia en toda la trayectoria. Se barre junto con la escala.
    "GUIDANCE_T_MAX": (1.0, 0.75, 0.5),
    # Autoguidance (Karras et al. 2024): en vez de guiar con la rama sin etiqueta, se guia con una version peor del
    # mismo modelo condicional (aqui, la misma red entrenada solo unos minutos): v = v_guia + w (v - v_guia).
    # Empuja hacia donde el modelo bueno y el malo discrepan sin recortar la diversidad. 0 minutos = desactivado.
    "AUTOGUIDANCE_MINUTES": 12.0,
    "AUTOGUIDANCE_SCALES": (1.5, 2.0, 2.5),
    # Puntos de muestreo adicionales que se evaluan con el mismo N que el modelo final (el barrido usa pocas
    # muestras y precision/recall dependen de N). Cada uno: (nombre, escala, t_max, usa_autoguidance) y, opcional,
    # un diccionario con mas opciones del muestreador: {"solver": "sde", "sde_noise": 1.0, "cads": (0.6, 0.9, 0.15)}
    # y del decoder: {"decoder": "base"} o {"decoder": 0.5} (mezcla de pesos de los dos decoders).
    # {"seed": 1} repite el punto con otra semilla de muestreo.
    "OPERATING_POINTS": (),
    # Punto de muestreo de la evaluacion final y de la galeria, fijado a mano: (escala, t_max, usa_autoguidance[, opciones]),
    # con las mismas opciones que OPERATING_POINTS, p. ej. (1.25, 1.0, True, {"cads": (0.5, 0.9, 0.15)}).
    # None = el que elija el barrido. Sirve para entregar un punto elegido con N completo (OPERATING_POINTS).
    # El valor por defecto es el punto entregado: autoguidance 1,25 con el integrador estocastico ("sde"), que es el
    # unico que cumple los cuatro objetivos del enunciado con 2 790 sinteticos (informe, tabla 3).
    "FINAL_POINT": (1.25, 1.0, True, {"solver": "sde"}),
    "OP_KEEP_IMAGES": False,                      # True: no borra las imagenes de cada punto (para medir despues su coherencia de etiqueta)
    "OP_GEN_PER_CLASS": None,                     # sinteticos del patron mas frecuente en cada punto; None = EVAL_GEN_PER_CLASS
    "SWEEP_SAMPLES_PER_CLASS": 100,
    "CLASS_BALANCE_POWER": 0.5,                   # 0 = sin balanceo, 1 = inverso a la frecuencia
    "MIXED_PRECISION": True,                      # FP16 autocast (T4 no soporta BF16)
    "DECODE_FP16": False,                         # decodificar el VAE en FP16 al generar (solo GPU); las cifras del informe usan FP32
    "DDPM_TRAIN_STEPS": 1000,
    "FM_LOGIT_NORMAL": True,                      # muestreo de t ~ logit-normal (SD3)
    # --- Piloto comparativo (mismo presupuesto de tiempo por configuracion) --------------------
    # Configuraciones adicionales del piloto, ademas del 2x2: (nombre, backbone, objetivo, usar REPA, dropout de
    # etiqueta por bloque). REPA en el piloto exige CFG["REPA"] = True para que se calculen los tokens del encoder.
    "PILOT_EXTRA_ARMS": (),
    "PILOT_MINUTES": 12.0,
    "PILOT_SAMPLES_PER_CLASS": 100,
    "PILOT_NFE": 25,
    # --- Entrenamiento completo ---------------------------------------------------------------
    # La ejecucion de 150 min (26k pasos) se corto con el KID aun bajando. 390 min dejan el notebook
    # entero (piloto, evaluacion y utilidad incluidos) por debajo de las 12 h de una sesion de Kaggle.
    "FULL_MINUTES": 390.0,                        # presupuesto total de GPU (se puede retomar)
    "FULL_MAX_STEPS": 200000,
    "CKPT_EVERY_MIN": 10.0,                       # guardar checkpoint en Drive cada N minutos
    # --- Generacion y evaluacion --------------------------------------------------------------
    "FINAL_SAMPLES_PER_CLASS": 200,               # galeria entregable: 200 parches por patron
    # El FID esta sesgado al alza con pocas muestras (dos mitades de reales con N=500 ya dan 34). Las
    # metricas se calculan con mas sinteticos por patron (la galeria son los primeros 200) y frente a
    # todos los parches reales (EVAL_REAL_MAX = None) o a una muestra aleatoria de ese tamano.
    "EVAL_GEN_PER_CLASS": 1000,
    "EVAL_REAL_MAX": None,
    # El suelo de reconstruccion del VAE se mide sobre una muestra: decodificar en FP32 todos los parches con
    # dos decoders cuesta ~55 min en una T4 y la estimacion no cambia. None = todos los parches de evaluacion.
    "VAE_FLOOR_N": 2000,
    "FINAL_NFE": 50,
    "EVAL_BATCH": 64,
    "DECODE_BATCH": 8,                            # imagenes por pasada del decoder del VAE (FP32, 256 px): 64 de golpe desborda la T4 con el generador cargado
    "PRDC_K": 5,
    # Encoder de patologia para una distancia de Frechet complementaria (FD-Phikon). Phikon-v2 (Owkin)
    # no esta gated en Hugging Face y cabe en una T4. None desactiva. Si falla la descarga se omite.
    "PATHOLOGY_ENCODER": "owkin/phikon-v2",
    "PROFILE_NFES": (10, 25, 50),
}

# __OVERRIDES__
if CFG["SMOKE_TEST"]:
    CFG.update({"RUN_PILOT": True, "RUN_UTILITY": True, "RUN_ABLATIONS": True, "REPA": bool(os.environ.get("SMOKE_REPA")), "REPA_LAYER": 1,
                "PILOT_EXTRA_ARMS": (("dit_fm_sin_dropout", "dit", "fm", False, False), ("dit_fm_repa", "dit", "fm", True, True)), "ABL_SOLVERS": (("euler", 2), ("heun", 2)), "ABL_SAMPLES_PER_CLASS": 3,
                "ABL_SYNTH_DOSES": (0, 4), "ABL_SEEDS": 1, "PATCH": 64, "STRIDE": 64, "MAX_PATCHES_PER_CLASS": 40, "N_DIHEDRAL_AUG": 2,
                "BATCH": 8, "PILOT_MINUTES": 0.15, "PILOT_SAMPLES_PER_CLASS": 4, "PILOT_NFE": 4,
                "FULL_MINUTES": 0.3, "FULL_MAX_STEPS": 30, "CKPT_EVERY_MIN": 0.1,
                "FINAL_SAMPLES_PER_CLASS": 6, "EVAL_GEN_PER_CLASS": 8, "GUIDANCE_SWEEP": (1.0, 1.5), "GUIDANCE_T_MAX": (1.0, 0.6), "AUTOGUIDANCE_MINUTES": 0.05, "AUTOGUIDANCE_SCALES": (2.0,), "OPERATING_POINTS": (("g1.5", 1.5, 1.0, False, {"seed": 1}), ("auto1.5", 1.5, 1.0, True, {"decoder": 0.5, "cfg_extra": (1.0, 0.75), "noise_scale": 1.02}), ("sde_cads", 1.5, 1.0, False, {"solver": "sde", "sde_noise": 1.0, "cads": (0.3, 0.9, 0.15)})), "SWEEP_SAMPLES_PER_CLASS": 3, "FINAL_NFE": 4, "PROFILE_NFES": (2, 4), "WARMUP_STEPS": 5,
                "EVAL_EVERY_STEPS": 15, "EVAL_SAMPLES_PER_CLASS": 3, "EVAL_NFE": 2,
                "PATHOLOGY_ENCODER": os.environ.get("SMOKE_PATH_ENCODER") or None,
                "UNET": {"block_out_channels": (32, 32, 64), "layers_per_block": 1,
                         "down": ("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
                         "up": ("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"), "attention_head_dim": 8},
                "DIT": {"num_layers": 2, "num_attention_heads": 2, "attention_head_dim": 16, "patch_size": 2},
                "WORK_DIR": os.environ.get("SMOKE_WORK_DIR", "/tmp/luad_smoke/work"),
                "OUTPUT_DIR": os.environ.get("SMOKE_OUTPUT_DIR", "/tmp/luad_smoke/out")})
    # La prueba de humo empieza siempre de cero: se borra lo que dejara una ejecucion anterior
    # (solo en la carpeta por defecto; si se indican otras con SMOKE_*_DIR no se toca nada).
    if not (os.environ.get("SMOKE_WORK_DIR") or os.environ.get("SMOKE_OUTPUT_DIR")):
        shutil.rmtree("/tmp/luad_smoke", ignore_errors=True)

# La imagen de Kaggle deriva de la de Colab y tambien trae /content: Kaggle se detecta primero.
IN_KAGGLE = os.path.isdir("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
IN_COLAB = (not IN_KAGGLE) and ("google.colab" in sys.modules or os.path.exists("/content"))
print("Colab:", IN_COLAB, "| Kaggle:", IN_KAGGLE, "| Python:", platform.python_version())
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 1. ENTORNO: dependencias, Google Drive, semillas, dispositivo
# =============================================================================================
def pip_install(packages):
    """Instala paquetes con el pip del interprete actual (sin magics, compatible con .py)."""
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])

# Colab (oct-2026) trae un torchao antiguo que rompe la importacion perezosa de diffusers (FqnToConfig). No se usa: se retira.
if "google.colab" in sys.modules or os.path.isdir("/content"):
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
REQUIRED = ["diffusers>=0.30", "transformers>=4.40", "clean-fid>=0.1.35", "prdc", "scipy", "h5py", "scikit-learn", "pillow", "tqdm"]
try:
    import diffusers, transformers, cleanfid, prdc, h5py  # noqa: F401
except ImportError:
    pip_install(REQUIRED)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

# Google Drive: persistencia de checkpoints, latentes y resultados entre sesiones de Colab.
if IN_COLAB and not CFG["SMOKE_TEST"]:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except Exception as e:  # ejecucion fuera de Colab o Drive no disponible
        print("Drive no montado:", e)
        CFG["OUTPUT_DIR"] = "/content/output_local"

# Kaggle: /kaggle/working se conserva como salida del kernel; /kaggle/input contiene los datasets adjuntos.
if IN_KAGGLE and not CFG["SMOKE_TEST"]:
    CFG["WORK_DIR"] = "/kaggle/tmp/work"
    CFG["OUTPUT_DIR"] = "/kaggle/working/APMD_LUAD_gen"
    if CFG["DATA_PATH"] is None:
        # Kaggle suele descomprimir los .zip de un dataset al montarlo: si no queda ningun .zip se indexa /kaggle/input entero.
        cands = [z for z in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True)) if "APMD_LUAD_gen" not in z]
        CFG["DATA_PATH"] = cands[0] if cands else "/kaggle/input"
    print("Entorno Kaggle detectado; datos:", CFG["DATA_PATH"])

# Equipo local (ni Colab ni Kaggle): /content no existe, asi que las rutas por defecto pasan a la carpeta actual.
# Se pueden fijar con las variables de entorno LUAD_WORK_DIR, LUAD_OUTPUT_DIR y LUAD_DATA_PATH.
IN_LOCAL = not IN_COLAB and not IN_KAGGLE
# En macOS y Windows los procesos de carga arrancan con "spawn": reejecutarian este script entero y no pueden
# serializar el redimensionador de clean-fid. Alli se carga en el proceso principal.
import multiprocessing
EVAL_WORKERS = 2 if multiprocessing.get_start_method() == "fork" else 0
if IN_LOCAL and not CFG["SMOKE_TEST"]:
    if CFG["WORK_DIR"].startswith("/content"):
        CFG["WORK_DIR"] = os.environ.get("LUAD_WORK_DIR", str(Path.cwd() / "work"))
    if CFG["OUTPUT_DIR"].startswith("/content"):
        CFG["OUTPUT_DIR"] = os.environ.get("LUAD_OUTPUT_DIR", str(Path.cwd() / "output_local"))
    if CFG["DATA_PATH"] is None:
        cands = [os.environ.get("LUAD_DATA_PATH"), "trainset.zip", "data/trainset.zip"]
        CFG["DATA_PATH"] = next((c for c in cands if c and Path(c).exists()), None)
    print("Entorno local; trabajo:", CFG["WORK_DIR"], "| salida:", CFG["OUTPUT_DIR"], "| datos:", CFG["DATA_PATH"])

WORK = Path(CFG["WORK_DIR"]); OUT = Path(CFG["OUTPUT_DIR"])
if CFG["PREV_OUTPUT"] and not CFG["SMOKE_TEST"]:
    prev = CFG["PREV_OUTPUT"]
    if prev == "auto":
        found = sorted(glob.glob("/kaggle/input/**/APMD_LUAD_gen", recursive=True)); prev = found[0] if found else None
    if not (prev and Path(prev).is_dir()):
        raise FileNotFoundError(f"PREV_OUTPUT={CFG['PREV_OUTPUT']!r}: no se encuentra la carpeta APMD_LUAD_gen de la ejecucion anterior")
    if not (OUT / "checkpoints").exists():
        shutil.copytree(prev, OUT, dirs_exist_ok=True, ignore=shutil.ignore_patterns("gallery"))
        print("Ejecucion anterior copiada desde", prev)
for d in [WORK, OUT, OUT / "data", OUT / "checkpoints", OUT / "results", OUT / "gallery", OUT / "latents"]:
    d.mkdir(parents=True, exist_ok=True)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

seed_everything(CFG["SEED"])
# GPU NVIDIA si la hay; si no, la GPU de un Mac (MPS); si no, CPU. LUAD_DEVICE fuerza uno concreto.
DEVICE = torch.device(os.environ.get("LUAD_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
USE_AMP = bool(CFG["MIXED_PRECISION"] and DEVICE.type == "cuda")   # en MPS se entrena en FP32
# Los rasgos de Inception (clean-fid, TorchScript) se extraen en CPU cuando no hay CUDA.
FEAT_DEVICE = DEVICE if DEVICE.type == "cuda" else torch.device("cpu")

def peak_mem_gb():
    """Memoria pico de GPU: exacta en CUDA; en MPS, la reservada por el driver en ese momento."""
    if DEVICE.type == "cuda": return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if DEVICE.type == "mps": return round(torch.mps.driver_allocated_memory() / 2**30, 2)
    return 0.0

ENV_INFO = {
    "python": platform.python_version(), "torch": torch.__version__, "diffusers": diffusers.__version__,
    "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else (platform.processor() or platform.machine()) + f" ({DEVICE.type})",
    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if DEVICE.type == "cuda" else 0,
    "seed": CFG["SEED"], "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
}
print(json.dumps(ENV_INFO, indent=2))
(OUT / "results" / "env_info.json").write_text(json.dumps(ENV_INFO, indent=2))
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 2. DATOS: localizar ANORAK, descomprimir en disco local e indexar imagenes y mascaras (.mat)
# =============================================================================================
import scipy.io
import h5py

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def make_synthetic_dataset(root, n_images=12, size=192):
    """Datos sinteticos para SMOKE_TEST: texturas de color por clase + mascara .mat por pixel."""
    root = Path(root); (root / "images").mkdir(parents=True, exist_ok=True); (root / "masks").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    ids = list(CFG["MASK_TO_CLASS"].keys())
    for i in range(n_images):
        cid = ids[i % len(ids)]
        base = np.array([200, 120 + 20 * cid, 180], dtype=np.float32)
        img = np.clip(base + rng.normal(0, 25, (size, size, 3)), 0, 255).astype(np.uint8)
        mask = np.full((size, size), cid, dtype=np.uint8)
        mask[: size // 8, :] = 0  # franja de "no tejido" para probar la pureza
        Image.fromarray(img).save(root / "images" / f"roi_{i:03d}.png")
        scipy.io.savemat(root / "masks" / f"roi_{i:03d}.mat", {"mask": mask})
    return root

def locate_dataset():
    """Devuelve una carpeta local con el dataset listo para indexar."""
    if CFG["SMOKE_TEST"]:
        return make_synthetic_dataset(WORK / "synthetic")
    src = CFG["DATA_PATH"]
    if src is None:
        zips = sorted(glob.glob(str(OUT / "data" / "*.zip")))
        if not zips:
            raise FileNotFoundError(f"No se encontro ningun .zip en {OUT/'data'}; fija CFG['DATA_PATH'].")
        src = zips[0]
    src = Path(src)
    if src.is_dir():
        return src
    dst = WORK / "dataset"
    if not dst.exists() or not any(dst.iterdir()):
        dst.mkdir(parents=True, exist_ok=True)
        print(f"Descomprimiendo {src} -> {dst} ...")
        with zipfile.ZipFile(src) as zf:
            zf.extractall(dst)
    return dst

def load_mat_array(path):
    """Devuelve el array 2D mas grande de un .mat (v5 via scipy, v7.3 via h5py)."""
    try:
        d = scipy.io.loadmat(path)
        if "mask" in d:  # variable oficial de ANORAK (xi11/AIgrading: loadmat(label_file)['mask'])
            return np.asarray(d["mask"])
        arrays = [v for k, v in d.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim >= 2]
    except NotImplementedError:
        arrays = []
        with h5py.File(path, "r") as f:
            f.visititems(lambda name, obj: arrays.append(np.array(obj).T) if isinstance(obj, h5py.Dataset) and obj.ndim >= 2 else None)
    if not arrays:
        raise ValueError(f"{path}: sin arrays 2D")
    arrays = [a if a.ndim == 2 else a[..., 0] if a.shape[-1] in (1,) else a for a in arrays]
    return max(arrays, key=lambda a: a.size)

def index_dataset(root):
    """Empareja cada imagen con su mascara .mat por nombre (tolerando sufijos tipo _mask)."""
    root = Path(root)
    images = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT}
    mats = {p.stem: p for p in root.rglob("*.mat")}
    def norm(s):
        for suf in ("_mask", "_label", "_gt", "_anno", "-mask", "mask"):
            if s.lower().endswith(suf):
                return s[: -len(suf)]
        return s
    mats_norm = {}
    for stem, p in mats.items():
        mats_norm.setdefault(norm(stem), p); mats_norm.setdefault(stem, p)
    pairs = [(images[s], mats_norm[s]) for s in sorted(images) if s in mats_norm]
    if not pairs and len(images) == len(mats) and len(images) > 0:
        print("AVISO: emparejando imagenes y mascaras por orden alfabetico (nombres distintos).")
        pairs = list(zip([images[k] for k in sorted(images)], [mats[k] for k in sorted(mats)]))
    print(f"Imagenes: {len(images)} | Mascaras .mat: {len(mats)} | Pares validos: {len(pairs)}")
    if not pairs:
        raise RuntimeError("No se pudo emparejar ninguna imagen con su mascara. Revisa la estructura del dataset.")
    return pairs

DATA_ROOT = locate_dataset()
PAIRS = index_dataset(DATA_ROOT)

# Inspeccion de las etiquetas realmente presentes (para validar MASK_TO_CLASS con los datos reales)
_vals = {}
for _, mp in PAIRS[: min(20, len(PAIRS))]:
    u, c = np.unique(load_mat_array(mp), return_counts=True)
    for a, b in zip(u.tolist(), c.tolist()):
        _vals[a] = _vals.get(a, 0) + b
print("Valores de mascara (muestra de 20 ROIs):", {int(k): int(v) for k, v in sorted(_vals.items())})
_unmapped = [k for k in _vals if int(k) not in CFG["MASK_TO_CLASS"] and int(k) not in (0, 1)]
if _unmapped:
    print(f"AVISO: valores de mascara no contemplados en MASK_TO_CLASS: {_unmapped}. Revisa el mapeo.")
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 3. EXTRACCION DE PARCHES PUROS + CONTROL DE CALIDAD
# =============================================================================================
# Criterios (documentados en el informe):
#   - tumor: >= MIN_TUMOR_FRACTION de los pixeles son tumor (cualquiera de los cinco patrones).
#   - pureza: >= MIN_TUMOR_PURITY de los pixeles de tumor son del patron dominante; ids excluidos
#     (cribriforme) < MAX_EXCLUDED_FRACTION del parche.
#   - tejido: >= MIN_TISSUE de pixeles no-fondo (fondo = brillo alto y saturacion baja).
#   - nitidez: varianza del Laplaciano en gris >= MIN_LAPLACIAN_VAR.
# GrandQC (Weng et al. 2024) opera sobre WSI a 5x-10x con OpenSlide y no es aplicable a parches
# individuales de 256 px a 20x, por lo que se implementa un QC ligero equivalente a nivel de parche.
PATCH_DIR = WORK / "patches"
MANIFEST = OUT / "results" / "patch_manifest.json"
CLASS_TO_IDX = {c: i for i, c in enumerate(CFG["CLASSES"])}
NUM_CLASSES = len(CFG["CLASSES"])
NULL_CLASS = NUM_CLASSES  # indice extra para classifier-free guidance

def tissue_fraction(patch):
    rgb = patch.astype(np.float32) / 255.0
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0.0)
    background = (mx > 0.85) & (sat < 0.10)
    return 1.0 - background.mean()

def laplacian_variance(patch):
    g = patch.astype(np.float32).mean(-1)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())

def extract_patches():
    if MANIFEST.exists() and PATCH_DIR.exists():
        man = json.loads(MANIFEST.read_text())
        if all((PATCH_DIR / c).exists() for c in CFG["CLASSES"]) and sum(man["counts"].values()) > 0:
            print("Parches ya extraidos:", man["counts"]); return man
    for c in CFG["CLASSES"]:
        (PATCH_DIR / c).mkdir(parents=True, exist_ok=True)
    P, S = CFG["PATCH"], CFG["STRIDE"]
    counts = {c: 0 for c in CFG["CLASSES"]}
    rejected = {"purity": 0, "tissue": 0, "blur": 0, "cap": 0}
    lut = np.zeros(256, dtype=np.int16) - 1            # -1 = otros / no tejido
    for mid in CFG["EXCLUDED_IDS"]:
        lut[int(mid)] = -2                              # -2 = patron excluido (cribriforme)
    for mid, cname in CFG["MASK_TO_CLASS"].items():
        lut[int(mid)] = CLASS_TO_IDX[cname]
    rejected["tumor"] = 0; rejected["excluded"] = 0
    for img_path, mat_path in tqdm(PAIRS, desc="Extrayendo parches"):
        img = np.asarray(Image.open(img_path).convert("RGB"))
        mask = load_mat_array(mat_path)
        if mask.shape[:2] != img.shape[:2]:
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((img.shape[1], img.shape[0]), Image.NEAREST))
        if CFG["SOURCE_MPP"] and CFG["TARGET_MPP"] and abs(CFG["SOURCE_MPP"] / CFG["TARGET_MPP"] - 1) > 1e-3:
            f = CFG["SOURCE_MPP"] / CFG["TARGET_MPP"]
            new_size = (max(P, int(round(img.shape[1] * f))), max(P, int(round(img.shape[0] * f))))
            img = np.asarray(Image.fromarray(img).resize(new_size, Image.LANCZOS))
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(new_size, Image.NEAREST))
        cls_map = lut[np.clip(mask, 0, 255).astype(np.int64)]
        H, W = img.shape[:2]
        S_min = min(S, CFG["STRIDE_RARE"])
        for y in range(0, H - P + 1, S_min):
            for x in range(0, W - P + 1, S_min):
                cm = cls_map[y:y + P, x:x + P]
                cnt = np.bincount((cm + 2).ravel(), minlength=NUM_CLASSES + 2)  # [excluido, otros, clase0..]
                tumor = int(cnt[2:].sum())
                if tumor / cm.size < CFG["MIN_TUMOR_FRACTION"]:
                    rejected["tumor"] += 1; continue
                if cnt[0] / cm.size >= CFG["MAX_EXCLUDED_FRACTION"]:
                    rejected["excluded"] += 1; continue
                best = int(np.argmax(cnt[2:]))
                if cnt[2 + best] / tumor < CFG["MIN_TUMOR_PURITY"]:
                    rejected["purity"] += 1; continue
                cname = CFG["CLASSES"][best]
                on_grid = (y % S == 0) and (x % S == 0)
                if not on_grid and cname not in CFG["RARE_CLASSES"]:
                    continue  # las clases frecuentes solo se muestrean en la rejilla sin solape
                if counts[cname] >= CFG["MAX_PATCHES_PER_CLASS"]:
                    rejected["cap"] += 1; continue
                patch = img[y:y + P, x:x + P]
                if tissue_fraction(patch) < CFG["MIN_TISSUE"]:
                    rejected["tissue"] += 1; continue
                if laplacian_variance(patch) < CFG["MIN_LAPLACIAN_VAR"]:
                    rejected["blur"] += 1; continue
                Image.fromarray(patch).save(PATCH_DIR / cname / f"{img_path.stem}_{y}_{x}.png")
                counts[cname] += 1
    man = {"counts": counts, "rejected": rejected, "n_rois": len(PAIRS), "patch": P, "stride": S,
           "stride_rare": CFG["STRIDE_RARE"], "rare_classes": CFG["RARE_CLASSES"],
           "min_tumor_purity": CFG["MIN_TUMOR_PURITY"], "min_tumor_fraction": CFG["MIN_TUMOR_FRACTION"],
           "source_mpp": CFG["SOURCE_MPP"], "target_mpp": CFG["TARGET_MPP"]}
    MANIFEST.write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))
    return man

PATCH_MANIFEST = extract_patches()
CLASS_COUNTS = PATCH_MANIFEST["counts"]
assert all(v > 0 for v in CLASS_COUNTS.values()), f"Alguna clase sin parches: {CLASS_COUNTS}"
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 4. VAE (congelado): suelo de reconstruccion y codificacion de latentes con aumentacion diedral
# =============================================================================================
# Trabajar en latente (factor 8) reduce el coste de 256x256x3 a 32x32x4: es lo que hace viable
# entrenar a 256 px en una T4 y es la practica estandar en LDM, SD3 y FLUX. El VAE impone un
# suelo de calidad (FID real vs reconstruido) que se mide aqui y se reporta en el informe.
from diffusers import AutoencoderKL

VAE = AutoencoderKL.from_pretrained(CFG["VAE_ID"]).to(DEVICE).eval()
VAE.requires_grad_(False)
VAE_DEC = VAE
if CFG["VAE_DECODER_ID"]:
    try:
        VAE_DEC = AutoencoderKL.from_pretrained(CFG["VAE_DECODER_ID"]).to(DEVICE).eval(); VAE_DEC.requires_grad_(False)
        print("Decoder alternativo cargado:", CFG["VAE_DECODER_ID"])
    except Exception as e:
        print("No se pudo cargar el decoder alternativo, se usa el del VAE base:", e)
SCALE = float(VAE.config.scaling_factor)
LAT = CFG["PATCH"] // 8

def list_patch_files():
    files, labels = [], []
    for c in CFG["CLASSES"]:
        fs = sorted((PATCH_DIR / c).glob("*.png"))
        files += fs; labels += [CLASS_TO_IDX[c]] * len(fs)
    return files, np.array(labels, dtype=np.int64)

def load_batch(paths):
    arr = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths]).astype(np.float32)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).div_(127.5).sub_(1.0)

def dihedral(x, k):
    """k in [0,8): rotaciones de 90 grados y flips (grupo diedral D4), invertible."""
    if k >= 4:
        x = torch.flip(x, dims=[-1])
    return torch.rot90(x, k % 4, dims=[-2, -1])

@torch.no_grad()
def vae_encode(x):
    with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
        z = VAE.encode(x.to(DEVICE)).latent_dist.mean  # media posterior: codificacion determinista
    return (z.float() * SCALE)

@torch.no_grad()
def vae_decode(z, dec=None):
    # Decodificacion por trozos: el decoder a 256 px es lo que mas VRAM pide. Por defecto en FP32. Con DECODE_FP16
    # se decodifica en FP16 (2,5 veces mas rapido en la T4, results/profiling_t4.json); si un trozo sale con
    # valores no numericos se repite en FP32.
    dec = dec or VAE_DEC
    half = bool(CFG["DECODE_FP16"] and DEVICE.type == "cuda"); xs = []
    for i in range(0, z.shape[0], CFG["DECODE_BATCH"]):
        zi = z[i:i + CFG["DECODE_BATCH"]].float() / SCALE
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            x = dec.decode(zi).sample.float()
        if half and not torch.isfinite(x).all(): x = dec.decode(zi).sample
        xs.append(x.clamp(-1, 1))
    return torch.cat(xs)

def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

FILES, LABELS = list_patch_files()
LAT_CACHE = OUT / "latents" / f"latents_p{CFG['PATCH']}_aug{CFG['N_DIHEDRAL_AUG']}_idx.pt"

if LAT_CACHE.exists():
    _c = torch.load(LAT_CACHE, map_location="cpu")
    LATENTS, LAT_LABELS, LAT_SRC, LAT_AUG = _c["latents"], _c["labels"], _c["src"], _c["aug"]
    print("Latentes cargados de cache:", tuple(LATENTS.shape))
else:
    zs, ys, srcs, augs = [], [], [], []
    t0 = time.time()
    for i in tqdm(range(0, len(FILES), CFG["VAE_BATCH"]), desc="Codificando latentes"):
        x = load_batch(FILES[i:i + CFG["VAE_BATCH"]])
        y = torch.from_numpy(LABELS[i:i + CFG["VAE_BATCH"]])
        for k in range(CFG["N_DIHEDRAL_AUG"]):
            zs.append(vae_encode(dihedral(x, k)).half().cpu()); ys.append(y)
            srcs.append(torch.arange(i, i + len(y))); augs.append(torch.full((len(y),), k))
    LATENTS, LAT_LABELS, LAT_SRC, LAT_AUG = torch.cat(zs), torch.cat(ys), torch.cat(srcs), torch.cat(augs)
    torch.save({"latents": LATENTS, "labels": LAT_LABELS, "src": LAT_SRC, "aug": LAT_AUG}, LAT_CACHE)
    print(f"Latentes: {tuple(LATENTS.shape)} en {time.time()-t0:.0f}s -> {LAT_CACHE}")

assert len(LATENTS) == len(FILES) * CFG["N_DIHEDRAL_AUG"] and torch.equal(LAT_LABELS[LAT_AUG == 0][torch.argsort(LAT_SRC[LAT_AUG == 0])], torch.from_numpy(LABELS)), \
    f"La cache de latentes {LAT_CACHE} no corresponde a los parches actuales: borrala para recalcularla."
LAT_MEAN, LAT_STD = LATENTS.float().mean().item(), LATENTS.float().std().item()
print(f"Estadisticas latentes: media={LAT_MEAN:.3f} std={LAT_STD:.3f} (ideal ~N(0,1) tras scaling_factor)")

# Suelo de reconstruccion del VAE: PSNR/SSIM y conjunto 'recon' para FID (se calcula en la seccion 7)
DECODERS = {"base": VAE} if VAE_DEC is VAE else {"base": VAE, "alt": VAE_DEC}
DECODER_IDS = {"base": CFG["VAE_ID"], "alt": CFG["VAE_DECODER_ID"]}
RECON_DIRS = {k: WORK / f"recon_{k}" for k in DECODERS}
FLOOR_REAL_DIR = WORK / "floor_real"     # los originales de los parches reconstruidos
for d in list(RECON_DIRS.values()) + [FLOOR_REAL_DIR]:
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
REAL_EVAL_DIR = WORK / "real_eval"; shutil.rmtree(REAL_EVAL_DIR, ignore_errors=True)
for c in CFG["CLASSES"]:
    (REAL_EVAL_DIR / c).mkdir(parents=True, exist_ok=True)

def gaussian_ssim(a, b):
    """SSIM simplificada (ventana gaussiana 11x11) en escala de grises, en [0,1]."""
    a = a.float().mean(1, keepdim=True); b = b.float().mean(1, keepdim=True)
    g = torch.exp(-(torch.arange(11, dtype=torch.float32) - 5) ** 2 / (2 * 1.5 ** 2)); g = (g / g.sum()).to(a.device)
    w = (g[:, None] * g[None, :])[None, None]
    mu_a, mu_b = F.conv2d(a, w, padding=5), F.conv2d(b, w, padding=5)
    s_a = F.conv2d(a * a, w, padding=5) - mu_a ** 2; s_b = F.conv2d(b * b, w, padding=5) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, padding=5) - mu_a * mu_b
    C1, C2 = (0.01 * 2) ** 2, (0.03 * 2) ** 2
    return (((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_a + s_b + C2))).mean().item()

psnrs, ssims = {k: [] for k in DECODERS}, {k: [] for k in DECODERS}
rng = np.random.default_rng(CFG["SEED"])
n_eval = len(FILES) if CFG["EVAL_REAL_MAX"] is None else min(len(FILES), CFG["EVAL_REAL_MAX"])
sel = rng.choice(len(FILES), n_eval, replace=False)
n_floor = n_eval if CFG["VAE_FLOOR_N"] is None else min(n_eval, CFG["VAE_FLOOR_N"])
for j in sel:
    shutil.copy(FILES[j], REAL_EVAL_DIR / CFG["CLASSES"][LABELS[j]] / FILES[j].name)
for i in tqdm(range(0, n_floor, CFG["VAE_BATCH"]), desc="Suelo VAE"):
    idx = sel[i:min(i + CFG["VAE_BATCH"], n_floor)]
    x = load_batch([FILES[j] for j in idx]); z = vae_encode(x)
    for k, dec in DECODERS.items():
        rec = vae_decode(z, dec).cpu()
        mse = ((x - rec) ** 2).mean(dim=(1, 2, 3)); psnrs[k] += (10 * torch.log10(4.0 / mse)).tolist()
        ssims[k].append(gaussian_ssim(x, rec))
        for j, im in zip(idx, to_uint8(rec)):
            Image.fromarray(im).save(RECON_DIRS[k] / FILES[j].name)
    for j in idx:
        shutil.copy(FILES[j], FLOOR_REAL_DIR / FILES[j].name)
VAE_FLOOR = {"n": int(n_floor), "decoders": {k: {"id": DECODER_IDS[k], "psnr_mean": float(np.mean(psnrs[k])),
                                                "ssim_mean": float(np.mean(ssims[k]))} for k in DECODERS}}
print("Suelo de reconstruccion VAE:", VAE_FLOOR)

# Objetivos de REPA: tokens del encoder de patologia para cada parche real (una sola pasada, en FP16).
# Para las 8 simetrias se gira/voltea la rejilla de tokens en vez de recalcular el encoder: es una
# aproximacion (un ViT no es exactamente equivariante) que evita guardar 8 veces mas rasgos.
REPA_TOK = None
if CFG["REPA"]:
    from transformers import AutoModel
    _enc = AutoModel.from_pretrained(CFG["REPA_ENCODER"]).to(DEVICE).eval(); _enc.requires_grad_(False)
    _mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1); _std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    toks = []
    with torch.no_grad():
        for i in tqdm(range(0, len(FILES), CFG["VAE_BATCH"]), desc="Tokens REPA"):
            x = (load_batch(FILES[i:i + CFG["VAE_BATCH"]]).to(DEVICE) + 1) / 2
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                h = _enc(pixel_values=(x - _mean) / _std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
            g = int(round(h.shape[1] ** 0.5))
            toks.append(h.reshape(h.shape[0], g, g, -1).permute(0, 3, 1, 2).half().cpu())   # (B, C, g, g)
    REPA_TOK = torch.cat(toks); del _enc
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    print("Tokens REPA:", tuple(REPA_TOK.shape), f"{REPA_TOK.numel() * 2 / 2**30:.1f} GB")
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 5. MODELOS Y OBJETIVOS: {UNet, DiT} x {DDPM eps-prediction, Flow Matching}
# =============================================================================================
from diffusers import UNet2DModel, DiTTransformer2DModel, DDPMScheduler, DDIMScheduler
from diffusers.training_utils import EMAModel

class PatchConvAsLinear(nn.Conv2d):
    """La convolucion de parches del DiT (nucleo = paso) calculada como unfold + lineal. Es la misma operacion
    con los mismos pesos; en MPS (macOS 27, torch 2.15) el gradiente de esa convolucion aborta el proceso."""
    def forward(self, x):
        k = self.kernel_size[0]; B, _, H, W = x.shape
        cols = F.unfold(x, k, stride=k).transpose(1, 2)
        return F.linear(cols, self.weight.flatten(1), self.bias).transpose(1, 2).reshape(B, -1, H // k, W // k)

def build_backbone(kind):
    """Backbones con conteo de parametros emparejado. Ambos condicionan por clase (indice NULL_CLASS
    = sin etiqueta) y por tiempo: la UNet suma el embedding de clase al de tiempo; el DiT modula cada
    bloque con adaLN-Zero (Peebles & Xie 2023)."""
    if kind == "unet":
        u = CFG["UNET"]
        return UNet2DModel(sample_size=LAT, in_channels=4, out_channels=4, layers_per_block=u["layers_per_block"],
                           block_out_channels=u["block_out_channels"], down_block_types=u["down"], up_block_types=u["up"],
                           attention_head_dim=u["attention_head_dim"], num_class_embeds=NUM_CLASSES + 1, norm_num_groups=32)
    if kind == "dit":
        d = CFG["DIT"]
        m = DiTTransformer2DModel(num_attention_heads=d["num_attention_heads"], attention_head_dim=d["attention_head_dim"],
                                     in_channels=4, out_channels=4, num_layers=d["num_layers"], sample_size=LAT,
                                     patch_size=d["patch_size"], num_embeds_ada_norm=NUM_CLASSES + 1, norm_type="ada_norm_zero")
        if DEVICE.type == "mps":
            m.pos_embed.proj.__class__ = PatchConvAsLinear
        if not CFG["DIT_BLOCK_LABEL_DROPOUT"]:
            for mod in m.modules():
                if type(mod).__name__ == "LabelEmbedding": mod.dropout_prob = 0.0
        return m
    raise ValueError(kind)

def forward(model, z, t, y):
    """Interfaz unificada: t en [0,1000] (float), y etiquetas long. Devuelve la prediccion (4 canales)."""
    return model(z, t, class_labels=y).sample

class Objective:
    """Define el proceso directo, la perdida y el muestreador para cada objetivo."""
    def __init__(self, kind):
        self.kind = kind
        if kind == "ddpm":
            self.sched = DDPMScheduler(num_train_timesteps=CFG["DDPM_TRAIN_STEPS"], beta_schedule="linear", prediction_type="epsilon")
            self.alphas_cumprod = self.sched.alphas_cumprod.to(DEVICE)

    def loss(self, model, x0, y):
        B = x0.shape[0]
        noise = torch.randn_like(x0)
        if self.kind == "ddpm":
            t = torch.randint(0, CFG["DDPM_TRAIN_STEPS"], (B,), device=x0.device)
            xt = self.sched.add_noise(x0, noise, t)
            pred = forward(model, xt, t.float(), y)
            return F.mse_loss(pred.float(), noise.float())
        # Flow Matching / rectified flow (Lipman 2023, Liu 2023): x_t = (1-t) x0 + t eps, objetivo v = eps - x0
        if CFG["FM_LOGIT_NORMAL"]:
            t = torch.sigmoid(torch.randn(B, device=x0.device))      # logit-normal (Esser et al. 2024, SD3)
        else:
            t = torch.rand(B, device=x0.device)
        tt = t.view(B, 1, 1, 1)
        xt = (1 - tt) * x0 + tt * noise
        pred = forward(model, xt, t * 1000.0, y)
        return F.mse_loss(pred.float(), (noise - x0).float())

    @torch.no_grad()
    def sample(self, model, y, nfe, guidance, generator=None, solver="euler", g_tmax=1.0, guide=None, sde_noise=1.0, cads=None, cfg_extra=None, noise_scale=1.0):
        """Genera latentes para las etiquetas y. Classifier-free guidance (Ho & Salimans 2022).
        solver="heun" (solo flow matching) corrige cada paso de Euler con una segunda evaluacion de la red:
        orden 2 a cambio de 2*nfe - 1 evaluaciones.
        solver="sde" (solo flow matching) integra la SDE inversa con las mismas marginales que la ODE
        (Euler-Maruyama, como en SiT, Ma et al. 2024): en cada paso quita ruido estimado y anade ruido nuevo,
        con g(t)^2 = sde_noise * t. El ultimo paso es determinista.
        cads=(tau1, tau2, s) activa CADS (Sadat et al. 2024): al principio del muestreo se anade ruido al
        embedding de la etiqueta (todo ruido para t >= tau2, nada para t <= tau1) para ganar diversidad.
        cfg_extra=(w, t_max) suma a autoguidance un termino de guia clasica, w * (con etiqueta - sin etiqueta), para
        t <= t_max: autoguidance corrige los errores del modelo y este termino empuja hacia la clase pedida.
        noise_scale multiplica el ruido inicial (1.0 = el de entrenamiento)."""
        hooks = []
        try:
            return self._sample(model, y, nfe, guidance, generator, solver, g_tmax, guide, sde_noise, cads, hooks, cfg_extra, noise_scale)
        finally:                                   # el hook de CADS se retira aunque el muestreo se interrumpa
            for h in hooks: h.remove()

    def _sample(self, model, y, nfe, guidance, generator, solver, g_tmax, guide, sde_noise, cads, hooks, cfg_extra=None, noise_scale=1.0):
        if self.kind == "ddpm" and (cads is not None or solver == "sde"):
            raise ValueError("CADS y solver='sde' solo estan implementados para flow matching")
        if cads is not None and not hasattr(model, "class_embedding"):
            raise ValueError("CADS necesita un modelo con class_embedding (la UNet)")
        B = y.shape[0]
        cads_state = {"gamma": 1.0}
        if cads is not None:
            tau1, tau2, c_s = cads
            def _noisy_label(mod, inp, out):
                g = cads_state["gamma"]
                if g >= 1.0: return out
                o = out.float(); n = torch.randn(o.shape, device=o.device, generator=generator)
                e = (g ** 0.5) * o + c_s * ((1 - g) ** 0.5) * n
                # reescalado a la media y desviacion del embedding original (psi = 1 en el articulo); aqui por muestra
                e = (e - e.mean(1, keepdim=True)) / (e.std(1, keepdim=True) + 1e-6) * o.std(1, keepdim=True) + o.mean(1, keepdim=True)
                keep = (inp[0] == NULL_CLASS).view(-1, 1)            # la rama sin etiqueta no se toca
                return torch.where(keep, o, e).to(out.dtype)
            hooks.append(model.class_embedding.register_forward_hook(_noisy_label))
            def set_gamma(t01): cads_state["gamma"] = float(min(1.0, max(0.0, (tau2 - t01) / max(tau2 - tau1, 1e-6))))
        else:
            def set_gamma(t01): pass
        if cfg_extra is not None and guide is None: raise ValueError("cfg_extra solo tiene sentido con autoguidance")
        z = torch.randn((B, 4, LAT, LAT), device=DEVICE, generator=generator) * float(noise_scale)
        y_null = torch.full_like(y, NULL_CLASS)
        t_scale = float(CFG["DDPM_TRAIN_STEPS"]) if self.kind == "ddpm" else 1000.0
        def guided(zt, t):
            set_gamma(float(t[0]) / t_scale)
            if guidance == 1.0 or float(t[0]) / t_scale > g_tmax:   # sin guia: una sola evaluacion de la red
                return forward(model, zt, t, y)
            if guide is not None:                                    # autoguidance: la referencia es el modelo peor, con etiqueta
                c, u = forward(model, zt, t, y), forward(guide, zt, t, y)
                out = u + guidance * (c - u)
                if cfg_extra is not None and float(t[0]) / t_scale <= cfg_extra[1]:
                    out = out + cfg_extra[0] * (c - forward(model, zt, t, y_null))
                return out
            out = forward(model, torch.cat([zt, zt]), torch.cat([t, t]), torch.cat([y, y_null]))
            c, u = out.chunk(2)
            return u + guidance * (c - u)
        if self.kind == "ddpm":
            # clip_sample=False: por defecto DDIM recorta x0 a [-1, 1], pensado para pixeles; los latentes del VAE se salen de ese rango
            ddim = DDIMScheduler(num_train_timesteps=CFG["DDPM_TRAIN_STEPS"], beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
            ddim.set_timesteps(nfe)
            for t in ddim.timesteps:
                tb = torch.full((B,), float(t), device=DEVICE)
                with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                    eps = guided(z, tb)
                z = ddim.step(eps.float(), t, z, eta=0.0).prev_sample
            return z
        # Euler ODE desde t=1 (ruido) hasta t=0 (datos)
        ts = torch.linspace(1.0, 0.0, nfe + 1, device=DEVICE)
        for i in range(nfe):
            t, t_next = ts[i], ts[i + 1]
            tb = torch.full((B,), float(t) * 1000.0, device=DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                v = guided(z, tb).float()
            z_euler = z + (t_next - t) * v
            if solver == "sde" and i < nfe - 1:
                # x_t = (1-t) x0 + t eps  =>  eps = x_t + (1-t) v ; score = -eps / t ; deriva inversa = v - g^2/2 * score
                dt = t_next - t; eps_hat = z + (1 - t) * v
                z = z_euler + 0.5 * sde_noise * eps_hat * dt + (sde_noise * t * (-dt)).sqrt() * torch.randn(z.shape, device=DEVICE, generator=generator)
            elif solver == "heun" and i < nfe - 1:
                with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                    v2 = guided(z_euler, torch.full((B,), float(t_next) * 1000.0, device=DEVICE)).float()
                z = z + (t_next - t) * 0.5 * (v + v2)
            else:
                z = z_euler
        return z

class RepaHead(nn.Module):
    """Alinea la salida de un bloque intermedio del DiT con los tokens del encoder de patologia."""
    def __init__(self, model):
        super().__init__()
        d = CFG["DIT"]; width = d["num_attention_heads"] * d["attention_head_dim"]
        self.proj = nn.Conv2d(width, REPA_TOK.shape[1], 3, padding=1)
        self.h = None
        block = model.transformer_blocks[min(CFG["REPA_LAYER"], len(model.transformer_blocks)) - 1]
        self.hook = block.register_forward_hook(lambda mod, inp, out: setattr(self, "h", out))
    def loss(self, src, aug):
        h = self.h.float(); B, N, C = h.shape; g = int(round(N ** 0.5))
        pred = self.proj(h.transpose(1, 2).reshape(B, C, g, g))
        tgt = REPA_TOK[src].to(h.device).float()
        tgt = torch.stack([dihedral(t, int(k)) for t, k in zip(tgt, aug)])
        if tgt.shape[-1] != g: tgt = F.interpolate(tgt, size=g, mode="bilinear", align_corners=False)
        tgt = (tgt - CFG["REPA_GAMMA"] * tgt.mean(dim=(2, 3), keepdim=True)) / (tgt.std(dim=(2, 3), keepdim=True) + 1e-6)
        return 1.0 - F.cosine_similarity(pred, tgt, dim=1).mean()

def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6

for k in ("unet", "dit"):
    print(f"{k}: {count_params(build_backbone(k)):.1f} M parametros")
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 6. BUCLE DE ENTRENAMIENTO: FP16 autocast, gradient accumulation, EMA, checkpoint/resume
# =============================================================================================
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

def make_loader(seed):
    ds = TensorDataset(LATENTS, LAT_LABELS, LAT_SRC, LAT_AUG)
    counts = torch.bincount(LAT_LABELS, minlength=NUM_CLASSES).float()
    w_class = counts.sum() / counts.clamp(min=1)
    w_class = w_class ** CFG["CLASS_BALANCE_POWER"]            # balanceo templado (sqrt-inverso por defecto)
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(w_class[LAT_LABELS], num_samples=len(ds), replacement=True, generator=g)
    return DataLoader(ds, batch_size=CFG["BATCH"], sampler=sampler, drop_last=True, num_workers=0, pin_memory=DEVICE.type == "cuda")

def lr_at(step):
    """Warmup lineal y LR constante. Si LR_DECAY_START no es None, desde ese paso el LR baja en coseno hasta
    LR_MIN en FULL_MAX_STEPS (fase final de afinado a LR bajo). Pensado para retomar un entrenamiento ya hecho:
    LR_DECAY_START es el paso del checkpoint y FULL_MAX_STEPS el paso final, que debe alcanzarse antes de FULL_MINUTES."""
    lr = CFG["LR"] * min(1.0, (step + 1) / CFG["WARMUP_STEPS"])
    s0 = CFG["LR_DECAY_START"]
    if s0 is not None and step >= s0:
        frac = min(1.0, (step - s0) / max(1, CFG["FULL_MAX_STEPS"] - s0))
        lr = CFG["LR_MIN"] + 0.5 * (CFG["LR"] - CFG["LR_MIN"]) * (1 + math.cos(math.pi * frac))
    return lr

def save_ckpt(path, model, ema, opt, scaler, state, repa=None):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "repa": repa.state_dict() if repa else None,
                "scaler": scaler.state_dict(), "state": state, "cfg": {k: v for k, v in CFG.items() if k not in ("UNET", "DIT")}}, tmp)
    os.replace(tmp, path)  # escritura atomica: nunca queda un checkpoint corrupto si Colab se cae

def train(backbone, objective_kind, run_name, minutes, max_steps, ckpt_path=None, log_every=50, eval_fn=None, use_repa=False):
    """Entrena hasta agotar `minutes` de GPU o `max_steps`. Si existe ckpt_path, retoma desde el.
    eval_fn(model_ema, obj) -> float (menor es mejor) se llama cada EVAL_EVERY_STEPS; se guarda el mejor EMA."""
    seed_everything(CFG["SEED"])
    model = build_backbone(backbone).to(DEVICE)
    obj = Objective(objective_kind)
    ema = EMAModel(model.parameters(), decay=CFG["EMA_DECAY"], use_ema_warmup=True, inv_gamma=1.0, power=0.75)
    repa = RepaHead(model).to(DEVICE) if (use_repa and backbone == "dit" and REPA_TOK is not None) else None
    params = list(model.parameters()) + (list(repa.parameters()) if repa else [])
    opt = torch.optim.AdamW(params, lr=CFG["LR"], betas=tuple(CFG["ADAM_BETAS"]), weight_decay=CFG["WEIGHT_DECAY"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    state = {"step": 0, "elapsed": 0.0, "losses": [], "run": run_name, "backbone": backbone, "objective": objective_kind,
             "evals": [], "best": None, "skipped_steps": 0}
    if ckpt_path and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"]); state = ck["state"]
        if repa and ck.get("repa"): repa.load_state_dict(ck["repa"])
        print(f"[{run_name}] retomando en step {state['step']} ({state['elapsed']/60:.1f} min acumulados)")
    ema.to(DEVICE)
    loader = make_loader(CFG["SEED"] + state["step"])
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    budget = minutes * 60.0
    t_start = time.time() - state["elapsed"]; t_last_ckpt = time.time()
    n_images = 0; t_window = time.time(); n_images_session = 0; t_session = time.time()
    t_excluded = 0.0; peak_train = 0.0   # tiempo de evaluaciones/checkpoints y pico de memoria solo de entrenamiento
    done = state["step"] >= max_steps or state["elapsed"] >= budget
    while not done:
        for i, (z, y, src, aug) in enumerate(loader):
            z = z.to(DEVICE, non_blocking=True).float(); y = y.to(DEVICE, non_blocking=True)
            drop = torch.rand(y.shape[0], device=DEVICE) < CFG["CFG_DROPOUT"]
            y = torch.where(drop, torch.full_like(y, NULL_CLASS), y)
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                loss = obj.loss(model, z, y) / CFG["GRAD_ACCUM"]
            if repa:   # la perdida que se registra sigue siendo la de flow matching, comparable entre ejecuciones
                l_repa = repa.loss(src, aug); total = loss + CFG["REPA_LAMBDA"] * l_repa / CFG["GRAD_ACCUM"]
            else:
                total = loss
            if not torch.isfinite(total):         # guardia FP16: se descarta el batch, no se corrompe el modelo
                state["skipped_steps"] += 1; opt.zero_grad(set_to_none=True); continue
            scaler.scale(total).backward()
            n_images += z.shape[0]; n_images_session += z.shape[0]
            if (i + 1) % CFG["GRAD_ACCUM"] != 0:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"])
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            ema.step(model.parameters())
            state["step"] += 1
            state["elapsed"] = time.time() - t_start
            if state["step"] % log_every == 0:
                ips = n_images / max(time.time() - t_window, 1e-6); n_images = 0; t_window = time.time()
                state["losses"].append([state["step"], float(loss.item() * CFG["GRAD_ACCUM"]), ips])
                if repa: state.setdefault("repa_losses", []).append([state["step"], float(l_repa.item())])
                print(f"[{run_name}] step {state['step']:6d} | loss {loss.item()*CFG['GRAD_ACCUM']:.4f} | {ips:7.1f} img/s | {state['elapsed']/60:6.1f} min")
            if eval_fn is not None and state["step"] % CFG["EVAL_EVERY_STEPS"] == 0:
                peak_train = max(peak_train, peak_mem_gb()); t_ev = time.time()
                ema.store(model.parameters()); ema.copy_to(model.parameters()); model.eval()
                score = float(eval_fn(model, obj)); model.train(); ema.restore(model.parameters())
                state["evals"].append([state["step"], score])
                if state["best"] is None or score < state["best"]["score"]:
                    state["best"] = {"step": state["step"], "score": score}
                    if ckpt_path:
                        torch.save({"ema": ema.state_dict(), "step": state["step"], "score": score},
                                   Path(ckpt_path).with_name(Path(ckpt_path).stem + "_best_ema.pt"))
                        save_ckpt(Path(ckpt_path), model, ema, opt, scaler, state, repa); t_last_ckpt = time.time()   # estado y mejor EMA siempre a la par
                if DEVICE.type == "cuda": torch.cuda.reset_peak_memory_stats()
                t_excluded += time.time() - t_ev; t_window = time.time(); n_images = 0
                print(f"[{run_name}] eval step {state['step']}: KID {score:.5f} (mejor {state['best']['score']:.5f} @ {state['best']['step']})")
            if ckpt_path and (time.time() - t_last_ckpt) > CFG["CKPT_EVERY_MIN"] * 60:
                save_ckpt(Path(ckpt_path), model, ema, opt, scaler, state, repa); t_last_ckpt = time.time()
            if state["step"] >= max_steps or state["elapsed"] >= budget:
                done = True; break
    state["params_M"] = round(count_params(model), 2)
    state.setdefault("peak_vram_train_gb", 0.0); state.setdefault("train_img_per_s", 0.0)
    if n_images_session > 0:  # si solo se ha cargado un checkpoint ya completo, se conservan las medidas previas
        state["peak_vram_train_gb"] = max(peak_train, peak_mem_gb())
        state["train_img_per_s"] = n_images_session / max(time.time() - t_session - t_excluded, 1e-6)
    if ckpt_path:
        save_ckpt(Path(ckpt_path), model, ema, opt, scaler, state, repa)
    best_path = Path(ckpt_path).with_name(Path(ckpt_path).stem + "_best_ema.pt") if ckpt_path else None
    if best_path and best_path.exists() and state["best"] is not None and state["evals"] and state["evals"][-1][1] > 1.10 * state["best"]["score"] \
            and torch.load(best_path, map_location="cpu")["step"] == state["best"]["step"]:   # margen del 10 %: el KID de seguimiento usa pocas muestras
        ema.load_state_dict(torch.load(best_path, map_location=DEVICE)["ema"])  # anti-memorizacion: mejor EMA por KID
        state["delivered"] = f"best_ema@{state['best']['step']}"
    else:
        state["delivered"] = "final_ema"
    ema.copy_to(model.parameters())   # se evalua y entrega siempre el modelo EMA
    if repa: repa.hook.remove(); state["repa"] = {"encoder": CFG["REPA_ENCODER"], "layer": CFG["REPA_LAYER"], "lambda": CFG["REPA_LAMBDA"]}
    model.eval()
    return model, obj, state

_MIX_DEC = {}
def mixed_decoder(which):
    """Decoder con el que se decodifica: None = el elegido (VAE_DEC), "base" o "alt", o un numero a en [0, 1]
    que mezcla los pesos de los dos decoders, (1 - a) * base + a * alt (los dos son afinados del mismo decoder)."""
    if which is None: return None
    if which in DECODERS: return DECODERS[which]
    if "alt" not in DECODERS: return DECODERS["base"]          # solo hay un decoder (p. ej. en la prueba de humo)
    a = float(which)
    if a not in _MIX_DEC:
        m = copy.deepcopy(DECODERS["base"]); sb, sa = DECODERS["base"].state_dict(), DECODERS["alt"].state_dict()
        m.load_state_dict({k: ((1 - a) * sb[k] + a * sa[k]) if k.startswith(("decoder.", "post_quant_conv.")) and sb[k].is_floating_point() else sb[k] for k in sb})
        _MIX_DEC[a] = m.eval()
    return _MIX_DEC[a]

@torch.no_grad()
def generate_to_dir(model, obj, out_dir, per_class, nfe, guidance, seed, solver="euler", g_tmax=1.0, guide=None, **sample_kw):
    """Genera `per_class` imagenes por patron en subcarpetas (formato que esperan clean-fid y prdc).
    `per_class` puede ser un entero o un diccionario patron -> numero de imagenes."""
    out_dir = Path(out_dir); shutil.rmtree(out_dir, ignore_errors=True)
    dec = mixed_decoder(sample_kw.pop("decoder", None))
    if DEVICE.type == "cuda": torch.cuda.empty_cache()  # libera la reserva del entrenamiento antes de muestrear y decodificar
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    timings = []
    for c in CFG["CLASSES"]:
        (out_dir / c).mkdir(parents=True, exist_ok=True)
        n = 0; n_c = per_class[c] if isinstance(per_class, dict) else per_class
        while n < n_c:
            b = min(CFG["EVAL_BATCH"], n_c - n)
            y = torch.full((b,), CLASS_TO_IDX[c], device=DEVICE, dtype=torch.long)
            if DEVICE.type == "cuda": torch.cuda.synchronize()
            t0 = time.time()
            z = obj.sample(model, y, nfe, guidance, generator=gen, solver=solver, g_tmax=g_tmax, guide=guide, **sample_kw)
            x = vae_decode(z, dec)
            if DEVICE.type == "cuda": torch.cuda.synchronize()
            timings.append((b, time.time() - t0))
            for im in to_uint8(x):
                Image.fromarray(im).save(out_dir / c / f"{c}_{n:04d}.png"); n += 1
    img_s = sum(b for b, _ in timings) / sum(t for _, t in timings)
    return out_dir, img_s
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 7. METRICAS: FID / KID (clean-fid), precision-recall (prdc), DCR relativo. Un solo extractor.
# =============================================================================================
from cleanfid import fid as cfid
from prdc import compute_prdc
from sklearn.neighbors import NearestNeighbors

FEAT_MODEL = cfid.build_feature_extractor("clean", FEAT_DEVICE, use_dataparallel=False)
_FEAT_CACHE = {}

def folder_features(folder):
    """Rasgos Inception-v3 (2048-d) con el preprocesado 'clean' (Parmar et al. 2022). Cacheado por ruta+mtime."""
    folder = str(folder)
    files = sorted(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True))
    key = (folder, len(files), max((os.path.getmtime(f) for f in files), default=0))
    if key not in _FEAT_CACHE:
        _FEAT_CACHE[key] = cfid.get_files_features(files, FEAT_MODEL, num_workers=EVAL_WORKERS, batch_size=CFG["EVAL_BATCH"],
                                                   device=FEAT_DEVICE, mode="clean", description=os.path.basename(folder), verbose=False)
    return _FEAT_CACHE[key]

def fid_from_feats(fr, fg):
    """Distancia de Frechet (Heusel et al. 2017) sobre rasgos ya extraidos, formulacion exacta sin sqrtm:
    Tr[(S1 S2)^1/2] = sum de valores singulares de Xr_c Xg_c^T / sqrt((n1-1)(n2-1)), con X centradas.
    Con N <= 1000 muestras cuesta milisegundos; scipy.linalg.sqrtm sobre 2048x2048 tarda ~1 min en CPU."""
    fr = np.asarray(fr, dtype=np.float64); fg = np.asarray(fg, dtype=np.float64)
    mu1, mu2 = fr.mean(0), fg.mean(0)
    xr, xg = fr - mu1, fg - mu2
    n1, n2 = max(len(fr) - 1, 1), max(len(fg) - 1, 1)
    tr1, tr2 = (xr ** 2).sum() / n1, (xg ** 2).sum() / n2
    sv = np.linalg.svd(xr @ xg.T, compute_uv=False)
    return float(((mu1 - mu2) ** 2).sum() + tr1 + tr2 - 2.0 * sv.sum() / np.sqrt(n1 * n2))

def kid_from_feats(fr, fg):
    """KID de clean-fid. Sus subconjuntos salen del generador global de numpy: se fija aqui para que el valor no
    dependa de cuantas llamadas hubo antes (y se restaura el estado para no alterar nada mas)."""
    st = np.random.get_state(); np.random.seed(CFG["SEED"])
    try: return float(cfid.kernel_distance(fr, fg))
    finally: np.random.set_state(st)

def equal_n(a, b, seed):
    """Submuestrea el conjunto mayor al tamano del menor (precision/recall dependen de ambos N)."""
    n = min(len(a), len(b)); rng = np.random.default_rng(seed)
    return (a if len(a) == n else a[rng.choice(len(a), n, replace=False)]), (b if len(b) == n else b[rng.choice(len(b), n, replace=False)])

def dcr_ratio(f_real, f_gen, seed=0):
    """Distance to Closest Record relativo: mediana de la distancia al vecino real mas cercano de los
    sinteticos, dividida por la misma mediana para reales 'holdout' frente a reales. ~1 = no memoriza;
    << 1 = copia parches de entrenamiento."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(f_real)); half = len(f_real) // 2
    ref, hold = f_real[idx[:half]], f_real[idx[half:]]
    nn = NearestNeighbors(n_neighbors=1).fit(ref)
    d_gen = nn.kneighbors(f_gen)[0][:, 0]; d_hold = nn.kneighbors(hold)[0][:, 0]
    return float(np.median(d_gen) / max(np.median(d_hold), 1e-8)), float(np.median(d_gen)), float(np.median(d_hold))

PATH_ENCODER = None
if CFG["PATHOLOGY_ENCODER"]:
    try:
        from transformers import AutoModel
        PATH_ENCODER = AutoModel.from_pretrained(CFG["PATHOLOGY_ENCODER"]).to(DEVICE).eval()
        PATH_ENCODER.requires_grad_(False)
        print("Encoder de patologia cargado:", CFG["PATHOLOGY_ENCODER"])
    except Exception as e:
        print("Encoder de patologia no disponible (se omite FD-patologia):", e)

_PATH_FEAT_CACHE = {}
@torch.no_grad()
def pathology_features(folder):
    """Token CLS de un ViT de patologia (Phikon-v2: 224 px, normalizacion ImageNet, 1024-d)."""
    folder = str(folder)
    files = sorted(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True))
    key = (folder, len(files), max((os.path.getmtime(f) for f in files), default=0))
    if key in _PATH_FEAT_CACHE: return _PATH_FEAT_CACHE[key]
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(files), CFG["EVAL_BATCH"]):
        x = (load_batch(files[i:i + CFG["EVAL_BATCH"]]).to(DEVICE) + 1) / 2
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False)
        out = PATH_ENCODER(pixel_values=(x - mean) / std)
        feats.append(out.last_hidden_state[:, 0].float().cpu().numpy())
    _PATH_FEAT_CACHE[key] = np.concatenate(feats).astype(np.float64)
    return _PATH_FEAT_CACHE[key]

def real_floor(feat_fn, real_dir, n, seed=0):
    """Suelo real-vs-real: FID/KID entre n reales y el resto de reales (disjuntos). Asi el suelo tiene los mismos
    tamanos de muestra que la comparacion a la que acompana (n sinteticos frente a todos los reales)."""
    fr = feat_fn(real_dir); rng = np.random.default_rng(seed); idx = rng.permutation(len(fr))
    n = min(n, len(fr) // 2)
    a, b = fr[idx[:n]], fr[idx[n:]]
    return {"fid": fid_from_feats(a, b), "kid": kid_from_feats(a, b), "n": int(n), "n_ref": int(len(b))}

def class_features(feat_fn, d):
    return {c: feat_fn(Path(d) / c) for c in CFG["CLASSES"]}

def matched_global(real_c, gen_c):
    """Conjuntos globales con la misma mezcla de patrones. Se generan igual numero de parches por patron,
    pero los reales estan desbalanceados (solido ~36%, micropapilar ~8%): comparar ambos tal cual penaliza
    al generador por una diferencia de proporciones que no es suya. Se usan todos los reales y, de cada
    patron, los primeros n_c sinteticos con n_c proporcional a su frecuencia real."""
    ratio = min(len(gen_c[c]) / max(len(real_c[c]), 1) for c in CFG["CLASSES"])
    fr = np.concatenate([real_c[c] for c in CFG["CLASSES"]])
    fg = np.concatenate([gen_c[c][:max(1, int(round(ratio * len(real_c[c]))))] for c in CFG["CLASSES"]])
    return fr, fg

def evaluate(gen_dir, real_dir, per_class=True):
    """Devuelve FID/KID global, precision/recall/density/coverage, DCR relativo y FID intra-clase."""
    rc, gc = class_features(folder_features, real_dir), class_features(folder_features, gen_dir)
    fr, fg = matched_global(rc, gc)
    fr_pr, fg_pr = equal_n(fr, fg, CFG["SEED"])     # precision/recall con el mismo numero de reales y sinteticos
    k = max(1, min(CFG["PRDC_K"], len(fr_pr) - 2))
    pr = compute_prdc(real_features=fr_pr, fake_features=fg_pr, nearest_k=k)
    ratio, d_gen, d_hold = dcr_ratio(fr, fg, CFG["SEED"])
    res = {"fid": fid_from_feats(fr, fg), "kid": kid_from_feats(fr, fg), "precision": float(pr["precision"]),
           "recall": float(pr["recall"]), "density": float(pr["density"]), "coverage": float(pr["coverage"]),
           "dcr_ratio": ratio, "dcr_gen": d_gen, "dcr_real_holdout": d_hold, "n_real": int(len(fr)), "n_gen": int(len(fg)), "n_prdc": int(len(fr_pr)),
           "floor_real_vs_real": real_floor(folder_features, real_dir, len(fg), CFG["SEED"])}
    if PATH_ENCODER is not None:
        prc_, pgc_ = class_features(pathology_features, real_dir), class_features(pathology_features, gen_dir)
        pr_, pg_ = matched_global(prc_, pgc_)
        res["fd_pathology"] = fid_from_feats(pr_, pg_); res["kid_pathology"] = kid_from_feats(pr_, pg_)
        res["floor_pathology"] = real_floor(pathology_features, real_dir, len(fg), CFG["SEED"])
        res["dcr_ratio_pathology"] = dcr_ratio(pr_, pg_, CFG["SEED"])[0]
    if per_class:
        res["per_class"] = {}
        for c in CFG["CLASSES"]:
            frc, fgc = rc[c], gc[c]
            frc_pr, fgc_pr = equal_n(frc, fgc, CFG["SEED"])
            kc = max(1, min(CFG["PRDC_K"], len(frc_pr) - 2))
            prc = compute_prdc(real_features=frc_pr, fake_features=fgc_pr, nearest_k=kc)
            res["per_class"][c] = {"fid": fid_from_feats(frc, fgc), "kid": kid_from_feats(frc, fgc),
                                   "precision": float(prc["precision"]), "recall": float(prc["recall"]),
                                   "n_real": int(len(frc)), "n_gen": int(len(fgc)),
                                   "floor": real_floor(folder_features, Path(real_dir) / c, len(fgc), CFG["SEED"])}
            if PATH_ENCODER is not None:
                res["per_class"][c]["kid_pathology"] = kid_from_feats(prc_[c], pgc_[c])
    return res

# Suelo del VAE en FID: reconstrucciones frente a sus originales (limite inferior alcanzable en latente)
for k, d in RECON_DIRS.items():
    VAE_FLOOR["decoders"][k]["fid_recon_vs_real"] = fid_from_feats(folder_features(FLOOR_REAL_DIR), folder_features(d))
    VAE_FLOOR["decoders"][k]["kid_recon_vs_real"] = kid_from_feats(folder_features(FLOOR_REAL_DIR), folder_features(d))
# Se decodifica con el decoder cuyo suelo de reconstruccion es mas bajo (KID, insesgado)
BEST_DEC = min(DECODERS, key=lambda k: VAE_FLOOR["decoders"][k]["kid_recon_vs_real"])
VAE_DEC = DECODERS[BEST_DEC]
VAE_FLOOR.update({k: v for k, v in VAE_FLOOR["decoders"][BEST_DEC].items() if k != "id"})
VAE_FLOOR["decoder"] = DECODER_IDS[BEST_DEC]
(OUT / "results" / "vae_floor.json").write_text(json.dumps(VAE_FLOOR, indent=2))
print("Suelo VAE:", VAE_FLOOR)
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 8. PILOTO 2x2 A IGUAL PRESUPUESTO DE GPU Y SELECCION POR RANKING AGREGADO (metodo MICCAI)
# =============================================================================================
# Se compara lo que la industria usa hoy (DiT + Flow Matching: SD3, FLUX, Sora, Movie Gen) frente a
# la alternativa clasica (UNet + DDPM) y los cruces, con el mismo tiempo de GPU por configuracion.
# La decision no se toma por autoridad bibliografica sino por metricas propias sobre ANORAK.
BASE_ARMS = [(f"{b}_{o}", b, o, False, CFG["DIT_BLOCK_LABEL_DROPOUT"]) for b, o in (("unet", "ddpm"), ("unet", "fm"), ("dit", "ddpm"), ("dit", "fm"))]
PILOT_CONFIGS = (BASE_ARMS + [tuple(a) for a in CFG["PILOT_EXTRA_ARMS"]]) if CFG["RUN_PILOT"] else []
PILOT_JSON = OUT / "results" / "pilot_results.json"
pilot = json.loads(PILOT_JSON.read_text()) if (PILOT_JSON.exists() and CFG["RUN_PILOT"]) else {}

for name, backbone, objective, arm_repa, arm_block_dropout in PILOT_CONFIGS:
    if name in pilot:
        print(f"[piloto] {name} ya evaluado:", {k: round(v, 3) for k, v in pilot[name].items() if isinstance(v, float)}); continue
    _saved = CFG["DIT_BLOCK_LABEL_DROPOUT"]; CFG["DIT_BLOCK_LABEL_DROPOUT"] = arm_block_dropout
    model, obj, state = train(backbone, objective, f"pilot_{name}", CFG["PILOT_MINUTES"], 10**9, ckpt_path=None, log_every=50, use_repa=arm_repa)
    CFG["DIT_BLOCK_LABEL_DROPOUT"] = _saved
    gen_dir, img_s = generate_to_dir(model, obj, WORK / "pilot_gen" / name, CFG["PILOT_SAMPLES_PER_CLASS"],
                                     CFG["PILOT_NFE"], CFG["GUIDANCE_SCALE"], CFG["SEED"])
    m = evaluate(gen_dir, REAL_EVAL_DIR, per_class=False)
    m.update({"steps": state["step"], "minutes": state["elapsed"] / 60, "params_M": state["params_M"],
              "train_img_per_s": state["train_img_per_s"], "sample_img_per_s": img_s,
              "peak_vram_train_gb": state["peak_vram_train_gb"], "final_loss": state["losses"][-1][1] if state["losses"] else None,
              "backbone": backbone, "objective": objective, "repa": bool(arm_repa and backbone == "dit" and REPA_TOK is not None),
              "block_label_dropout": bool(arm_block_dropout) if backbone == "dit" else None})
    pilot[name] = m
    PILOT_JSON.write_text(json.dumps(pilot, indent=2))
    del model; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None

def aggregated_rank(results, keys=(("fid", True), ("precision", False), ("recall", False), ("dcr_ratio", None))):
    """Rank medio: FID menor es mejor; precision/recall mayor es mejor; DCR mejor cuanto mas cerca de 1."""
    names = list(results)
    ranks = {n: [] for n in names}
    for key, lower_better in keys:
        vals = {n: results[n][key] for n in names}
        if lower_better is None:
            vals = {n: abs(v - 1.0) for n, v in vals.items()}; lower_better = True
        order = sorted(names, key=lambda n: vals[n] if lower_better else -vals[n])
        for r, n in enumerate(order, 1):
            ranks[n].append(r)
    return {n: float(np.mean(r)) for n, r in ranks.items()}

if pilot:
    RANKS = aggregated_rank(pilot)
    # el entrenamiento largo se elige entre las cuatro configuraciones del 2x2; las adicionales son solo comparacion
    WINNER = min((a[0] for a in BASE_ARMS if a[0] in RANKS), key=lambda n: (RANKS[n], pilot[n]["fid"]))
else:
    RANKS = {}
    WINNER = f"{CFG['MODEL']}_{CFG['OBJECTIVE']}"
    print("Piloto desactivado (CFG['RUN_PILOT']=False). Configuracion:", WINNER)
if pilot: print("\nPILOTO (igual tiempo de GPU por configuracion)")
print(f"{'config':10s} {'steps':>6s} {'FID':>7s} {'KID':>7s} {'prec':>6s} {'rec':>6s} {'DCR':>6s} {'img/s tr':>9s} {'VRAM GB':>8s} {'rank':>5s}")
for n in pilot:
    p = pilot[n]
    print(f"{n:10s} {p['steps']:6d} {p['fid']:7.2f} {p['kid']:7.4f} {p['precision']:6.3f} {p['recall']:6.3f} {p['dcr_ratio']:6.3f} {p['train_img_per_s']:9.1f} {p['peak_vram_train_gb']:8.2f} {RANKS[n]:5.2f}")
print("Configuracion seleccionada:", WINNER)
if pilot: (OUT / "results" / "pilot_ranking.json").write_text(json.dumps({"ranks": RANKS, "winner": WINNER}, indent=2))
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 9. ENTRENAMIENTO COMPLETO DE LA CONFIGURACION GANADORA (retomable desde Drive)
# =============================================================================================
BEST_BACKBONE, BEST_OBJECTIVE = WINNER.split("_")
FULL_CKPT = OUT / "checkpoints" / f"full_{WINNER}.pt"
def quick_kid(model, obj):
    """KID (insesgado, fiable con pocas muestras) de un lote pequeno frente a los reales de evaluacion."""
    d, _ = generate_to_dir(model, obj, WORK / "quick_eval", CFG["EVAL_SAMPLES_PER_CLASS"], CFG["EVAL_NFE"], CFG["GUIDANCE_SCALE"], CFG["SEED"] + 7)
    return kid_from_feats(folder_features(REAL_EVAL_DIR), folder_features(d))

MODEL, OBJ, FULL_STATE = train(BEST_BACKBONE, BEST_OBJECTIVE, f"full_{WINNER}", CFG["FULL_MINUTES"], CFG["FULL_MAX_STEPS"],
                               ckpt_path=FULL_CKPT, log_every=100, eval_fn=quick_kid, use_repa=CFG["REPA"])
summary = {k: v for k, v in FULL_STATE.items() if k != "losses"}
summary["loss_curve"] = FULL_STATE["losses"]
(OUT / "results" / "full_training.json").write_text(json.dumps(summary, indent=2))
# Pesos EMA del generador en formato diffusers (entregable 2: enlace de descarga desde Drive)
MODEL.save_pretrained(OUT / "checkpoints" / f"generator_{WINNER}_ema")
print("Entrenamiento completo:", {k: v for k, v in summary.items() if k != "loss_curve"})
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 10. GALERIA FINAL (200 parches por patron) + METRICAS FINALES + PROFILING
# =============================================================================================
# Barrido de la escala de guia con el modelo final; se elige por el ranking agregado del enunciado.
SWEEP = {}
for g in CFG["GUIDANCE_SWEEP"]:
    for tm in (CFG["GUIDANCE_T_MAX"] if float(g) != 1.0 else (1.0,)):     # sin guia el intervalo no cambia nada
        key = f"{g}@{tm}"
        d, ips = generate_to_dir(MODEL, OBJ, WORK / "sweep" / key, CFG["SWEEP_SAMPLES_PER_CLASS"], CFG["FINAL_NFE"], float(g), CFG["SEED"] + 3, g_tmax=float(tm))
        SWEEP[key] = evaluate(d, REAL_EVAL_DIR, per_class=False)
        SWEEP[key].update({"guidance": float(g), "t_max": float(tm), "img_per_s": ips, "autoguidance": False})
GUIDE = None
GUIDE_DIR = OUT / "checkpoints" / f"guide_{WINNER}"
_fp = CFG["FINAL_POINT"]
if _fp and ((BEST_OBJECTIVE == "ddpm" and len(_fp) > 3 and (_fp[3].get("solver") == "sde" or _fp[3].get("cads") is not None)) or (_fp[2] and CFG["AUTOGUIDANCE_MINUTES"] <= 0)):
    print("FINAL_POINT no es aplicable a este modelo (SDE y CADS son solo de flow matching; autoguidance necesita AUTOGUIDANCE_MINUTES > 0): se usa el punto que elija el barrido.")
    CFG["FINAL_POINT"] = None
if CFG["AUTOGUIDANCE_MINUTES"] > 0 and (SWEEP or any(p[3] for p in CFG["OPERATING_POINTS"]) or (CFG["FINAL_POINT"] and CFG["FINAL_POINT"][2])):
    if (GUIDE_DIR / "config.json").exists():       # guia de una ejecucion anterior (PREV_OUTPUT)
        GUIDE = type(MODEL).from_pretrained(GUIDE_DIR).to(DEVICE).eval(); guide_state = {"step": None}
        print("Modelo guia cargado de", GUIDE_DIR)
    else:
        GUIDE, _, guide_state = train(BEST_BACKBONE, BEST_OBJECTIVE, "guia", CFG["AUTOGUIDANCE_MINUTES"], 10**9, ckpt_path=None, log_every=200)
        GUIDE.save_pretrained(GUIDE_DIR)
    for w in (CFG["AUTOGUIDANCE_SCALES"] if SWEEP else ()):
        key = f"auto{w}"
        d, ips = generate_to_dir(MODEL, OBJ, WORK / "sweep" / key, CFG["SWEEP_SAMPLES_PER_CLASS"], CFG["FINAL_NFE"], float(w), CFG["SEED"] + 3, guide=GUIDE)
        SWEEP[key] = evaluate(d, REAL_EVAL_DIR, per_class=False)
        SWEEP[key].update({"guidance": float(w), "t_max": 1.0, "img_per_s": ips, "autoguidance": True, "guide_steps": guide_state["step"]})
SWEEP_RANKS = aggregated_rank(SWEEP) if SWEEP else {}
BEST_KEY = min(SWEEP_RANKS, key=lambda n: (SWEEP_RANKS[n], SWEEP[n]["fid"])) if SWEEP else None
BEST_G = SWEEP[BEST_KEY]["guidance"] if SWEEP else float(CFG["GUIDANCE_SCALE"])
BEST_TMAX = SWEEP[BEST_KEY]["t_max"] if SWEEP else 1.0
BEST_GUIDE = GUIDE if (SWEEP and SWEEP[BEST_KEY]["autoguidance"]) else None
if CFG["FINAL_POINT"]:
    BEST_G, BEST_TMAX = float(CFG["FINAL_POINT"][0]), float(CFG["FINAL_POINT"][1])
    if CFG["FINAL_POINT"][2] and GUIDE is None: raise ValueError("FINAL_POINT pide autoguidance y no hay modelo guia (AUTOGUIDANCE_MINUTES = 0)")
    BEST_GUIDE = GUIDE if CFG["FINAL_POINT"][2] else None; BEST_KEY = "FINAL_POINT"
BEST_KW = dict(CFG["FINAL_POINT"][3]) if CFG["FINAL_POINT"] and len(CFG["FINAL_POINT"]) > 3 else {}   # CADS, SDE o decoder
if BEST_KW.get("cads") is not None and not hasattr(MODEL, "class_embedding"): raise ValueError("FINAL_POINT pide CADS, que solo esta implementado para la UNet")
(OUT / "results" / "guidance_sweep.json").write_text(json.dumps({"results": SWEEP, "ranks": SWEEP_RANKS, "selected": {"guidance": BEST_G, "t_max": BEST_TMAX, "autoguidance": BEST_GUIDE is not None, "key": BEST_KEY}}, indent=2))
for g in SWEEP:
    print(f"guia {g}: FID {SWEEP[g]['fid']:.2f} | KID {SWEEP[g]['kid']:.4f} | precision {SWEEP[g]['precision']:.3f} | recall {SWEEP[g]['recall']:.3f} | DCR {SWEEP[g]['dcr_ratio']:.3f} | {SWEEP[g]['img_per_s']:.1f} img/s | rank {SWEEP_RANKS[g]:.2f}")
print("Guia seleccionada:", BEST_KEY, "| escala", BEST_G, "| t_max", BEST_TMAX, "| autoguidance", BEST_GUIDE is not None)

# Conjunto de evaluacion (semilla distinta a la del barrido). La galeria entregable son sus primeros
# FINAL_SAMPLES_PER_CLASS parches de cada patron.
EVAL_GEN_DIR = WORK / "eval_gen"
N_EVAL_GEN = max(CFG["EVAL_GEN_PER_CLASS"], CFG["FINAL_SAMPLES_PER_CLASS"])
if DEVICE.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
EVAL_GEN_DIR, final_img_s = generate_to_dir(MODEL, OBJ, EVAL_GEN_DIR, N_EVAL_GEN, CFG["FINAL_NFE"], BEST_G, CFG["SEED"] + 1, g_tmax=BEST_TMAX, guide=BEST_GUIDE, **BEST_KW)
peak_vram_infer = peak_mem_gb()
GALLERY_DIR = OUT / "gallery" / WINNER; shutil.rmtree(GALLERY_DIR, ignore_errors=True)
for c in CFG["CLASSES"]:
    (GALLERY_DIR / c).mkdir(parents=True)
    for f in sorted((EVAL_GEN_DIR / c).glob("*.png"))[:CFG["FINAL_SAMPLES_PER_CLASS"]]:
        shutil.copy(f, GALLERY_DIR / c / f.name)

FINAL = evaluate(EVAL_GEN_DIR, REAL_EVAL_DIR, per_class=True)
FINAL["gallery_only"] = evaluate(GALLERY_DIR, REAL_EVAL_DIR, per_class=False)   # las mismas metricas solo con la galeria entregada
FINAL.update({"winner": WINNER, "nfe": CFG["FINAL_NFE"], "guidance": BEST_G, "guidance_t_max": BEST_TMAX, "autoguidance": BEST_GUIDE is not None, "sampler_options": {k: (list(v) if isinstance(v, tuple) else v) for k, v in BEST_KW.items()}, "guidance_sweep_ranks": SWEEP_RANKS,
              "vae_floor": VAE_FLOOR, "class_counts_real": CLASS_COUNTS})

# Profiling de muestreo: img/s en funcion del numero de evaluaciones de la red (NFE) y VRAM pico
PROFILE = {"peak_vram_train_gb": FULL_STATE["peak_vram_train_gb"], "peak_vram_infer_gb": peak_vram_infer,
           "params_M": FULL_STATE["params_M"], "train_img_per_s": FULL_STATE["train_img_per_s"], "sampling": {}}
y_prof = torch.full((CFG["EVAL_BATCH"],), 0, device=DEVICE, dtype=torch.long)
for nfe in CFG["PROFILE_NFES"]:
    OBJ.sample(MODEL, y_prof[:2], nfe, BEST_G, g_tmax=BEST_TMAX, guide=BEST_GUIDE)  # warm-up
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    t0 = time.time(); z = OBJ.sample(MODEL, y_prof, nfe, BEST_G, g_tmax=BEST_TMAX, guide=BEST_GUIDE); x = vae_decode(z)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    PROFILE["sampling"][str(nfe)] = {"img_per_s": y_prof.shape[0] / (time.time() - t0)}
FINAL["profile"] = PROFILE
(OUT / "results" / "final_metrics.json").write_text(json.dumps(FINAL, indent=2))

def real_pr_reference(real_dir, n, seed):
    """Precision/recall entre dos mitades de reales, como referencia de lo que da la metrica con datos reales y el
    mismo N. Dos repartos: parches al azar y por ROI (parches de una misma ROI nunca caen en las dos mitades)."""
    files = sorted(glob.glob(os.path.join(str(real_dir), "**", "*.png"), recursive=True))
    fr = folder_features(real_dir); rng = np.random.default_rng(seed); out = {}
    rois = sorted({Path(f).name.rsplit("_", 2)[0] for f in files}); rng.shuffle(rois)
    half = set(rois[::2]); in_a = np.array([Path(f).name.rsplit("_", 2)[0] in half for f in files])
    perm = rng.permutation(len(fr))
    for name, (ia, ib) in {"parches_al_azar": (perm[:len(fr) // 2], perm[len(fr) // 2:]),
                           "por_roi": (np.where(in_a)[0], np.where(~in_a)[0])}.items():
        m = min(n, len(ia), len(ib))
        a, b = fr[rng.choice(ia, m, replace=False)], fr[rng.choice(ib, m, replace=False)]
        pr = compute_prdc(real_features=a, fake_features=b, nearest_k=max(1, min(CFG["PRDC_K"], m - 2)))
        out[name] = {"precision": float(pr["precision"]), "recall": float(pr["recall"]), "n": int(m)}
    return out

# Puntos de muestreo adicionales con el mismo N y la misma mezcla de patrones que la evaluacion final
if CFG["OPERATING_POINTS"]:
    ratio_op = min((CFG["OP_GEN_PER_CLASS"] or N_EVAL_GEN) / max(n, 1) for n in CLASS_COUNTS.values())
    per_class_op = {c: max(1, int(round(ratio_op * CLASS_COUNTS[c]))) for c in CFG["CLASSES"]}
    OP = {"n_per_class": per_class_op, "nfe": CFG["FINAL_NFE"], "points": {},
          "real_vs_real_pr": real_pr_reference(REAL_EVAL_DIR, sum(per_class_op.values()), CFG["SEED"])}
    print("Precision/recall real-vs-real:", OP["real_vs_real_pr"])
    (OUT / "results" / "operating_points.json").write_text(json.dumps(OP, indent=2))
    for name, g, tm, auto, *extra in CFG["OPERATING_POINTS"]:
        kw = dict(extra[0]) if extra else {}
        if auto and GUIDE is None: print("Punto", name, "omitido: no hay modelo guia"); continue
        if kw.get("cads") is not None and not hasattr(MODEL, "class_embedding"): print("Punto", name, "omitido: CADS solo esta implementado para la UNet"); continue
        d, ips = generate_to_dir(MODEL, OBJ, WORK / "op" / name, per_class_op, CFG["FINAL_NFE"], float(g), CFG["SEED"] + 1 + int(kw.pop("seed", 0)), g_tmax=float(tm), guide=GUIDE if auto else None, **kw)
        # per_class aqui usa n sinteticos proporcional a la frecuencia real: no es comparable con FINAL["per_class"]
        OP["points"][name] = evaluate(d, REAL_EVAL_DIR, per_class=True)
        OP["points"][name].update({"guidance": float(g), "t_max": float(tm), "autoguidance": bool(auto), "img_per_s": ips, "sampler": kw})
        r = OP["points"][name]; print(f"punto {name}: FID {r['fid']:.2f} | precision {r['precision']:.3f} | recall {r['recall']:.3f} | DCR {r['dcr_ratio']:.3f} | n {r['n_gen']}")
        (OUT / "results" / "operating_points.json").write_text(json.dumps(OP, indent=2))
        if not CFG["OP_KEEP_IMAGES"]: shutil.rmtree(d, ignore_errors=True)

print(f"\nRESULTADOS FINALES ({WINNER}, NFE={CFG['FINAL_NFE']}, CFG={BEST_G} con t_max={BEST_TMAX}, {FINAL['n_gen']} sinteticos vs {FINAL['n_real']} reales)")
go = FINAL["gallery_only"]; print(f"Solo galeria ({go['n_gen']} sinteticos): FID {go['fid']:.2f} (suelo {go['floor_real_vs_real']['fid']:.2f}) | precision {go['precision']:.3f} | recall {go['recall']:.3f}")
print(f"Decoder VAE: {VAE_FLOOR['decoder']}")
print(f"FID global {FINAL['fid']:.2f} | KID {FINAL['kid']:.4f} | precision {FINAL['precision']:.3f} | recall {FINAL['recall']:.3f} | DCR ratio {FINAL['dcr_ratio']:.3f}")
print(f"Suelo VAE: FID {VAE_FLOOR['fid_recon_vs_real']:.2f} | PSNR {VAE_FLOOR['psnr_mean']:.2f} dB | SSIM {VAE_FLOOR['ssim_mean']:.3f}")
fl = FINAL["floor_real_vs_real"]; print(f"Suelo real-vs-real (n={fl['n']}): FID {fl['fid']:.2f} | KID {fl['kid']:.4f}")
if "fd_pathology" in FINAL:
    print(f"FD-patologia ({CFG['PATHOLOGY_ENCODER']}): {FINAL['fd_pathology']:.2f} (suelo {FINAL['floor_pathology']['fid']:.2f}) | KID-patologia {FINAL['kid_pathology']:.4f} | DCR-patologia {FINAL['dcr_ratio_pathology']:.3f}")
print("Checkpoint entregado:", FULL_STATE.get("delivered"), "| pasos saltados por no-finito:", FULL_STATE.get("skipped_steps"))
print(f"{'patron':15s} {'n_real':>6s} {'FID':>7s} {'FIDsuelo':>8s} {'KID':>7s} {'KIDsuelo':>8s} {'prec':>6s} {'rec':>6s}")
for c, r in FINAL["per_class"].items():
    print(f"{c:15s} {r['n_real']:6d} {r['fid']:7.2f} {r['floor']['fid']:8.2f} {r['kid']:7.4f} {r['floor']['kid']:8.4f} {r['precision']:6.3f} {r['recall']:6.3f}")
print("Profiling:", json.dumps(PROFILE, indent=2))
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 11. FIGURAS PARA EL INFORME Y EMPAQUETADO DE ENTREGABLES
# =============================================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = OUT / "results" / "figures"; FIG_DIR.mkdir(exist_ok=True)

def grid_figure(real_dir, gen_dir, n_per_class, path):
    fig, axes = plt.subplots(NUM_CLASSES, 2 * n_per_class, figsize=(2 * n_per_class * 1.6, NUM_CLASSES * 1.7))
    for r, c in enumerate(CFG["CLASSES"]):
        reals = sorted((Path(real_dir) / c).glob("*.png"))[:n_per_class]
        gens = sorted((Path(gen_dir) / c).glob("*.png"))[:n_per_class]
        for j in range(2 * n_per_class):
            ax = axes[r, j]; ax.set_xticks([]); ax.set_yticks([])
            src = reals if j < n_per_class else gens; k = j if j < n_per_class else j - n_per_class
            if k < len(src): ax.imshow(Image.open(src[k]))
            else: ax.axis("off")
            if r == 0: ax.set_title("real" if j < n_per_class else "sintético", fontsize=8)
        axes[r, 0].set_ylabel(c, fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)

grid_figure(REAL_EVAL_DIR, GALLERY_DIR, 4, FIG_DIR / "fig_real_vs_sintetico.png")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
lc = np.array(FULL_STATE["losses"]) if FULL_STATE["losses"] else np.zeros((1, 3))
ax[0].plot(lc[:, 0], lc[:, 1]); ax[0].set_xlabel("step"); ax[0].set_ylabel("loss"); ax[0].set_title(f"Entrenamiento {WINNER}")
if pilot:
    names = list(pilot); ax[1].bar(names, [pilot[n]["fid"] for n in names]); ax[1].set_ylabel("FID (piloto)"); ax[1].tick_params(axis="x", rotation=20)
else:
    ax[1].bar(list(FINAL["per_class"]), [FINAL["per_class"][c]["fid"] for c in FINAL["per_class"]]); ax[1].set_ylabel("FID intra-clase"); ax[1].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_loss_y_piloto.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 3))
nfes = [int(k) for k in PROFILE["sampling"]]; ax.plot(nfes, [PROFILE["sampling"][str(k)]["img_per_s"] for k in nfes], marker="o")
ax.set_xlabel("NFE (pasos de muestreo)"); ax.set_ylabel("img/s"); ax.set_title(ENV_INFO["device"]); plt.tight_layout()
plt.savefig(FIG_DIR / "fig_throughput.png", dpi=150); plt.close(fig)

# Zip de la galeria (entregable 3) y resumen en Markdown para el informe
shutil.make_archive(str(OUT / "gallery" / f"gallery_{WINNER}"), "zip", GALLERY_DIR)
lines = [f"# Resumen {WINNER}", "", "| metrica | valor |", "|---|---|"]
for k in ("fid", "kid", "precision", "recall", "density", "coverage", "dcr_ratio"):
    lines.append(f"| {k} | {FINAL[k]:.4f} |")
for k in ("fd_pathology", "kid_pathology", "dcr_ratio_pathology"):
    if k in FINAL: lines.append(f"| {k} | {FINAL[k]:.4f} |")
lines.append(f"| suelo real-vs-real FID / KID (n={FINAL['floor_real_vs_real']['n']}) | {FINAL['floor_real_vs_real']['fid']:.2f} / {FINAL['floor_real_vs_real']['kid']:.4f} |")
lines.append(f"| n sinteticos / n reales | {FINAL['n_gen']} / {FINAL['n_real']} |")
lines.append(f"| guia (barrido): escala / t_max | {FINAL['guidance']} / {FINAL['guidance_t_max']} |")
go = FINAL["gallery_only"]
lines.append(f"| solo galeria (n={go['n_gen']}): FID / suelo / precision / recall | {go['fid']:.2f} / {go['floor_real_vs_real']['fid']:.2f} / {go['precision']:.3f} / {go['recall']:.3f} |")
lines += ["", "| decoder VAE | PSNR | SSIM | FID recon | KID recon |", "|---|---|---|---|---|"]
for k, r in VAE_FLOOR["decoders"].items():
    lines.append(f"| {r['id']}{' (usado)' if r['id'] == VAE_FLOOR['decoder'] else ''} | {r['psnr_mean']:.2f} | {r['ssim_mean']:.3f} | {r['fid_recon_vs_real']:.2f} | {r['kid_recon_vs_real']:.4f} |")
if SWEEP: lines += ["", "| guia@t_max | FID | precision | recall | DCR | rank |", "|---|---|---|---|---|---|"]
for g in SWEEP:
    lines.append(f"| {g} | {SWEEP[g]['fid']:.2f} | {SWEEP[g]['precision']:.3f} | {SWEEP[g]['recall']:.3f} | {SWEEP[g]['dcr_ratio']:.3f} | {SWEEP_RANKS[g]:.2f} |")
lines += ["", "| patron | n_real | FID | FID suelo | KID | KID suelo | precision | recall |", "|---|---|---|---|---|---|---|---|"]
for c, r in FINAL["per_class"].items():
    lines.append(f"| {c} | {r['n_real']} | {r['fid']:.2f} | {r['floor']['fid']:.2f} | {r['kid']:.4f} | {r['floor']['kid']:.4f} | {r['precision']:.3f} | {r['recall']:.3f} |")
if pilot: lines += ["", "| piloto | steps | FID | precision | recall | DCR | rank |", "|---|---|---|---|---|---|---|"]
for n in pilot:
    lines.append(f"| {n} | {pilot[n]['steps']} | {pilot[n]['fid']:.2f} | {pilot[n]['precision']:.3f} | {pilot[n]['recall']:.3f} | {pilot[n]['dcr_ratio']:.3f} | {RANKS[n]:.2f} |")
(OUT / "results" / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
print("\nEntregables en:", OUT)
for p in sorted(OUT.rglob("*")):
    if p.is_file() and p.suffix in (".json", ".md", ".zip", ".png") and "gallery/" + WINNER not in str(p):
        print("  ", p.relative_to(OUT))
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 12. UTILIDAD DIAGNOSTICA: clasificador de parches con y sin parches sinteticos
# =============================================================================================
# El objetivo clinico es rebalancear biobancos para entrenar clasificadores (p. ej. el flujo de
# CLAM de Mahmood Lab, que agrega parches por multiple instance learning para graduar la slide).
# Se mide a nivel de parche: (a) coherencia de etiqueta: un clasificador entrenado con reales
# reconoce la clase de los sinteticos; (b) aumento: entrenar con reales + sinteticos mejora o no
# el macro-F1 y el recall del micropapilar sobre un test real nunca visto.
import torchvision
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import f1_score, recall_score, accuracy_score

CLS_MAX_PER_CLASS = 10 if CFG["SMOKE_TEST"] else 800
CLS_STEPS = 6 if CFG["SMOKE_TEST"] else 250    # pasos de gradiente fijos: anadir sinteticos no da mas entrenamiento
CLS_BATCH = 8 if CFG["SMOKE_TEST"] else 64

def roi_of(p):
    """Los parches se llaman <ROI>_<y>_<x>.png: la ROI de origen es el nombre sin las dos coordenadas."""
    return Path(p).name.rsplit("_", 2)[0]

def split_real(seed, test_frac=0.25):
    """Division train/test por ROI: todos los parches de una ROI caen del mismo lado. Dividir por parche filtraria
    informacion (parches contiguos de la misma ROI y, en el micropapilar, parches solapados al 50 %).
    Se recorren los patrones del mas escaso al mas frecuente anadiendo ROIs al test hasta cubrir test_frac de cada uno."""
    rng = np.random.default_rng(seed)
    files = {c: sorted((PATCH_DIR / c).glob("*.png")) for c in CFG["CLASSES"]}
    test_rois = set()
    for c in sorted(CFG["CLASSES"], key=lambda c: len(files[c])):
        rois = sorted({roi_of(p) for p in files[c]}); rng.shuffle(rois)
        n_test = sum(roi_of(p) in test_rois for p in files[c])
        for r in rois:
            if n_test >= test_frac * len(files[c]): break
            if r not in test_rois:
                test_rois.add(r); n_test += sum(roi_of(p) == r for p in files[c])
    train, test = [], []
    for c in CFG["CLASSES"]:
        tr = [p for p in files[c] if roi_of(p) not in test_rois]; te = [p for p in files[c] if roi_of(p) in test_rois]
        rng.shuffle(tr); rng.shuffle(te)
        train += [(p, CLASS_TO_IDX[c]) for p in tr[:CLS_MAX_PER_CLASS]]; test += [(p, CLASS_TO_IDX[c]) for p in te[:CLS_MAX_PER_CLASS]]
    assert not ({roi_of(p) for p, _ in train} & {roi_of(p) for p, _ in test})
    return train, test

class PatchDS(torch.utils.data.Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train
        self.norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0
        if self.train: x = dihedral(x, random.randrange(8))
        x = F.interpolate(x[None], size=224, mode="bilinear", align_corners=False)[0]
        return self.norm(x), y

def train_classifier(items, seed):
    seed_everything(seed)
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if not CFG["SMOKE_TEST"] else None)
    net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES); net = net.to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    dl = DataLoader(PatchDS(items, True), batch_size=CLS_BATCH, shuffle=True, num_workers=EVAL_WORKERS, drop_last=True)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    net.train(); step = 0
    while step < CLS_STEPS:
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                loss = F.cross_entropy(net(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            step += 1
            if step >= CLS_STEPS: break
    return net.eval()

@torch.no_grad()
def predict(net, items):
    dl = DataLoader(PatchDS(items, False), batch_size=CLS_BATCH, shuffle=False, num_workers=EVAL_WORKERS)
    preds = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            preds += net(x.to(DEVICE)).argmax(1).cpu().tolist()
    return np.array(preds), np.array([y for _, y in items])

def report(y_true, y_pred):
    mp = CLASS_TO_IDX["micropapillary"]
    return {"acc": float(accuracy_score(y_true, y_pred)), "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "recall_micropapillary": float(recall_score(y_true == mp, y_pred == mp, zero_division=0))}

def run_utility_study():
    """Media y desviacion sobre varias divisiones por ROI. Limitacion que no se puede evitar sin reentrenar el
    generador: este se entreno con todos los parches, incluidas las ROIs que aqui hacen de test."""
    synth_items = [(p, CLASS_TO_IDX[c]) for c in CFG["CLASSES"] for p in sorted((GALLERY_DIR / c).glob("*.png"))]
    runs = {"real_only_on_real_test": [], "real_only_on_synthetic": [], "real_plus_synth_on_real_test": []}
    for seed in range(CFG["ABL_SEEDS"]):
        train_items, test_items = split_real(CFG["SEED"] + seed)
        net_real = train_classifier(train_items, CFG["SEED"] + seed)
        runs["real_only_on_real_test"].append(report(*predict(net_real, test_items)[::-1]))
        runs["real_only_on_synthetic"].append(report(*predict(net_real, synth_items)[::-1]))      # coherencia de etiqueta
        net_aug = train_classifier(train_items + synth_items, CFG["SEED"] + seed)
        runs["real_plus_synth_on_real_test"].append(report(*predict(net_aug, test_items)[::-1]))    # aumento de datos
    util = {"n_train_real": len(train_items), "n_test_real": len(test_items), "n_synth": len(synth_items),
            "n_splits": CFG["ABL_SEEDS"], "split": "por ROI", "classifier_steps": CLS_STEPS, "per_split": runs, "std": {}}
    for k, rs in runs.items():
        util[k] = {m: float(np.mean([r[m] for r in rs])) for m in rs[0]}
        util["std"][k] = {m: float(np.std([r[m] for r in rs])) for m in rs[0]}
    (OUT / "results" / "diagnostic_utility.json").write_text(json.dumps(util, indent=2))
    print(json.dumps(util, indent=2))
    return util

UTILITY = run_utility_study() if CFG["RUN_UTILITY"] else print("Estudio de utilidad desactivado (CFG['RUN_UTILITY']=False).")
''')

# ---------------------------------------------------------------------------------------------
CELLS.append(r'''
# =============================================================================================
# 13. EXPERIMENTOS ADICIONALES SOBRE EL MODELO ENTRENADO
# =============================================================================================
# (A) calidad frente a coste de muestreo, (B) memorizacion parche a parche, (C) rebalanceo de un
# micropapilar escaso con parches sinteticos, (D) coherencia de etiqueta de los sinteticos.
from sklearn.metrics import confusion_matrix

def png_list(d):
    return sorted(glob.glob(os.path.join(str(d), "**", "*.png"), recursive=True))

def run_ablations():
    abl = {}
    # --- (A) Solver y numero de pasos: cuanta calidad cuesta cada imagen por segundo ---------------------
    abl["solver"] = {}
    for solver, steps in CFG["ABL_SOLVERS"]:
        if OBJ.kind != "fm" and solver != "euler": continue
        name = f"{solver}_{steps}"
        d, ips = generate_to_dir(MODEL, OBJ, WORK / "abl" / name, CFG["ABL_SAMPLES_PER_CLASS"], steps, BEST_G, CFG["SEED"] + 11, solver=solver, g_tmax=BEST_TMAX, guide=BEST_GUIDE)
        m = evaluate(d, REAL_EVAL_DIR, per_class=False)
        per_step = 1 if BEST_G == 1.0 else 2          # con guia cada paso evalua la red dos veces (con y sin etiqueta)
        abl["solver"][name] = {"solver": solver, "steps": steps, "network_evals": (steps if solver == "euler" else 2 * steps - 1) * per_step,
                               "img_per_s": ips, **{k: m[k] for k in ("fid", "kid", "precision", "recall", "dcr_ratio", "fd_pathology", "kid_pathology") if k in m}}
        print(name, {k: round(v, 4) for k, v in abl["solver"][name].items() if isinstance(v, float)})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for solver, mk in (("euler", "o"), ("heun", "s")):
        rows = sorted((r for r in abl["solver"].values() if r["solver"] == solver), key=lambda r: r["network_evals"])
        if not rows: continue
        ax[0].plot([r["network_evals"] for r in rows], [r["kid"] for r in rows], marker=mk, label=solver)
        ax[1].plot([r["img_per_s"] for r in rows], [r["kid"] for r in rows], marker=mk, label=solver)
    ax[0].set_xlabel("evaluaciones de la red por imagen"); ax[0].set_ylabel("KID (menor es mejor)"); ax[0].set_xscale("log"); ax[0].legend()
    ax[1].set_xlabel(f"img/s ({ENV_INFO['device']})"); ax[1].set_ylabel("KID"); ax[1].legend()
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig_calidad_vs_coste.png", dpi=150); plt.close(fig)

    # --- (B) Memorizacion: distancia de cada sintetico a su vecino real mas cercano (rasgos Inception) ---
    # Referencia: distancia de cada real a su vecino real mas cercano (excluido el mismo). Un generador que
    # copia tendria distancias mucho menores que las que hay entre parches reales distintos.
    abl["memorization"] = {}; pairs = {}
    fig, ax = plt.subplots(1, NUM_CLASSES, figsize=(3.1 * NUM_CLASSES, 2.8), squeeze=False)
    # El generador se entreno con las 8 simetrias de cada parche y los rasgos de Inception no son invariantes a
    # giros: una copia girada no pareceria cercana. Por eso se toma, para cada sintetico de la galeria, la distancia
    # minima sobre sus 8 simetrias. La referencia real-real excluye los parches de la misma ROI (contiguos o solapados).
    for ci, c in enumerate(CFG["CLASSES"]):
        fr = folder_features(REAL_EVAL_DIR / c); rfiles, gfiles = png_list(REAL_EVAL_DIR / c), png_list(GALLERY_DIR / c)
        nn_ = NearestNeighbors(n_neighbors=min(50, len(fr))).fit(fr)
        dks, iks = [], []
        for k in range(8):
            dk_dir = WORK / "mem_aug" / f"k{k}" / c; shutil.rmtree(dk_dir, ignore_errors=True); dk_dir.mkdir(parents=True)
            for j0 in range(0, len(gfiles), CFG["EVAL_BATCH"]):
                for f, im in zip(gfiles[j0:j0 + CFG["EVAL_BATCH"]], to_uint8(dihedral(load_batch(gfiles[j0:j0 + CFG["EVAL_BATCH"]]), k))):
                    Image.fromarray(im).save(dk_dir / Path(f).name)
            d_, i_ = nn_.kneighbors(folder_features(dk_dir), n_neighbors=1); dks.append(d_[:, 0]); iks.append(i_[:, 0])
        dks, iks = np.stack(dks), np.stack(iks); kbest = dks.argmin(0)
        dg, ig = dks.min(0), iks[kbest, np.arange(dks.shape[1])]
        d_all, i_all = nn_.kneighbors(fr); rrois = [roi_of(f) for f in rfiles]
        dr = np.array([next((d for d, i in zip(d_all[q, 1:], i_all[q, 1:]) if rrois[i] != rrois[q]), d_all[q, -1]) for q in range(len(fr))])
        fg = dks.T
        thr = float(np.percentile(dr, 1))
        abl["memorization"][c] = {"median_gen_to_real": float(np.median(dg)), "median_real_to_real": float(np.median(dr)),
                                  "min_gen_to_real": float(dg.min()), "p1_real_to_real": thr,
                                  "frac_gen_below_p1_real": float((dg < thr).mean()), "n_gen": int(len(fg)), "n_real": int(len(fr))}
        order = np.argsort(dg)[:3]; pairs[c] = [(gfiles[j], rfiles[ig[j]], float(dg[j])) for j in order]
        a = ax[0, ci]; a.hist(dr, bins=30, alpha=0.6, density=True, label="real-real"); a.hist(dg, bins=30, alpha=0.6, density=True, label="sintetico-real")
        a.set_title(c, fontsize=9); a.set_yticks([]); a.set_xlabel("distancia al vecino real")
        if ci == 0: a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig_memorizacion_hist.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(NUM_CLASSES, 6, figsize=(6 * 1.5, NUM_CLASSES * 1.6), squeeze=False)
    for r, c in enumerate(CFG["CLASSES"]):
        for k in range(3):
            for j in range(2):
                a = axes[r, 2 * k + j]; a.set_xticks([]); a.set_yticks([])
                if k < len(pairs[c]):
                    a.imshow(Image.open(pairs[c][k][j])); a.set_title(("sintetico" if j == 0 else f"real, d={pairs[c][k][2]:.1f}"), fontsize=6)
        axes[r, 0].set_ylabel(c, fontsize=8)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig_memorizacion_vecinos.png", dpi=150); plt.close(fig)
    print("Memorizacion:", json.dumps(abl["memorization"], indent=1))

    # --- (C) Micropapilar escaso: se conserva una fraccion de los reales y se anaden sinteticos -----------
    # Ojo al interpretarlo: el generador se entreno con TODOS los micropapilares. Esto mide cuanta informacion
    # del patron conservan los sinteticos (cota superior de la utilidad), no un escenario real de escasez.
    mp = CLASS_TO_IDX["micropapillary"]
    synth_mp = [(p, mp) for p in sorted((EVAL_GEN_DIR / "micropapillary").glob("*.png"))]
    abl["rare_class"] = {"keep_fraction": CFG["ABL_RARE_KEEP"], "doses": {}}
    for seed in range(CFG["ABL_SEEDS"]):
        train_items, test_items = split_real(CFG["SEED"] + seed)
        rare = [it for it in train_items if it[1] == mp]; rest = [it for it in train_items if it[1] != mp]
        kept = rare[:max(1, int(round(CFG["ABL_RARE_KEEP"] * len(rare))))]
        configs = [("todos_los_reales", train_items)] + [(str(n), rest + kept + synth_mp[:n]) for n in CFG["ABL_SYNTH_DOSES"]]
        for name, items in configs:
            rep_ = report(*predict(train_classifier(items, CFG["SEED"] + seed), test_items)[::-1])
            abl["rare_class"]["doses"].setdefault(name, []).append(rep_)
        abl["rare_class"]["n_real_micropapillary_kept"] = len(kept); abl["rare_class"]["n_real_micropapillary_all"] = len(rare)
    summ = {n: {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))] for k in rs[0]} for n, rs in abl["rare_class"]["doses"].items()}
    abl["rare_class"]["mean_std"] = summ
    for n, v in summ.items():
        print(f"micropapilar escaso | sinteticos anadidos {n:>16s}: recall micropapilar {v['recall_micropapillary'][0]:.3f} +- {v['recall_micropapillary'][1]:.3f} | macro-F1 {v['macro_f1'][0]:.3f}")
    doses = [str(n) for n in CFG["ABL_SYNTH_DOSES"]]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.errorbar(range(len(doses)), [summ[d]["recall_micropapillary"][0] for d in doses], yerr=[summ[d]["recall_micropapillary"][1] for d in doses], marker="o", capsize=3)
    ax.axhline(summ["todos_los_reales"]["recall_micropapillary"][0], ls="--", color="gray", label="con todos los reales")
    ax.set_xticks(range(len(doses))); ax.set_xticklabels(doses); ax.set_xlabel("micropapilares sinteticos anadidos"); ax.set_ylabel("recall micropapilar (test real)"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig_micropapilar_escaso.png", dpi=150); plt.close(fig)

    # --- (D) Coherencia de etiqueta: clasificador entrenado solo con reales, evaluado sobre la galeria ----
    train_items, test_items = split_real(CFG["SEED"])
    net = train_classifier(train_items, CFG["SEED"])
    synth_items = [(p, CLASS_TO_IDX[c]) for c in CFG["CLASSES"] for p in sorted((GALLERY_DIR / c).glob("*.png"))]
    labels = list(range(NUM_CLASSES))
    pr_s, y_s = predict(net, synth_items); pr_r, y_r = predict(net, test_items)
    abl["label_fidelity"] = {"classes": CFG["CLASSES"], "confusion_synthetic": confusion_matrix(y_s, pr_s, labels=labels).tolist(),
                             "confusion_real_test": confusion_matrix(y_r, pr_r, labels=labels).tolist(),
                             "acc_synthetic": float((pr_s == y_s).mean()), "acc_real_test": float((pr_r == y_r).mean())}
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.8))
    for a, (cm, title) in zip(ax, ((abl["label_fidelity"]["confusion_real_test"], "test real"), (abl["label_fidelity"]["confusion_synthetic"], "sinteticos"))):
        cm = np.array(cm, dtype=float); cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        a.imshow(cm, vmin=0, vmax=1, cmap="Blues"); a.set_title(title, fontsize=9)
        a.set_xticks(labels); a.set_yticks(labels); a.set_xticklabels([c[:5] for c in CFG["CLASSES"]], fontsize=7); a.set_yticklabels([c[:5] for c in CFG["CLASSES"]], fontsize=7)
        for i in labels:
            for j in labels: a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 0.5 else "black")
        a.set_xlabel("prediccion"); a.set_ylabel("patron pedido")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig_coherencia_etiqueta.png", dpi=150); plt.close(fig)
    print("Coherencia de etiqueta: acc sinteticos", round(abl["label_fidelity"]["acc_synthetic"], 3), "| acc test real", round(abl["label_fidelity"]["acc_real_test"], 3))

    # --- (E) Sonda lineal sobre el encoder de patologia --------------------------------------------------
    # Segundo juez de la coherencia de etiqueta, independiente del ResNet: una regresion logistica sobre los rasgos
    # congelados de Phikon-v2, entrenada con parches reales (division por ROI) y aplicada a la galeria sintetica.
    if PATH_ENCODER is not None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        test_rois = {roi_of(p) for p, _ in test_items}
        Xr, yr, is_test = [], [], []
        for c in CFG["CLASSES"]:
            f = pathology_features(REAL_EVAL_DIR / c); Xr.append(f); yr += [CLASS_TO_IDX[c]] * len(f)
            is_test += [roi_of(q) in test_rois for q in png_list(REAL_EVAL_DIR / c)]
        Xr, yr, is_test = np.concatenate(Xr), np.array(yr), np.array(is_test)
        Xs = np.concatenate([pathology_features(GALLERY_DIR / c) for c in CFG["CLASSES"]])
        ys = np.concatenate([[CLASS_TO_IDX[c]] * len(pathology_features(GALLERY_DIR / c)) for c in CFG["CLASSES"]])
        sc = StandardScaler().fit(Xr[~is_test]); probe = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(Xr[~is_test]), yr[~is_test])
        pr_te, pr_sy = probe.predict(sc.transform(Xr[is_test])), probe.predict(sc.transform(Xs))
        abl["linear_probe"] = {"encoder": CFG["PATHOLOGY_ENCODER"], "n_train_real": int((~is_test).sum()), "n_test_real": int(is_test.sum()),
                               "acc_real_test": float((pr_te == yr[is_test]).mean()), "acc_synthetic": float((pr_sy == ys).mean()),
                               "macro_f1_real_test": float(f1_score(yr[is_test], pr_te, average="macro")),
                               "confusion_real_test": confusion_matrix(yr[is_test], pr_te, labels=labels).tolist(),
                               "confusion_synthetic": confusion_matrix(ys, pr_sy, labels=labels).tolist(),
                               "per_class_acc_synthetic": {c: float((pr_sy[ys == CLASS_TO_IDX[c]] == CLASS_TO_IDX[c]).mean()) for c in CFG["CLASSES"]}}
        print("Sonda lineal Phikon-v2: acc test real", round(abl["linear_probe"]["acc_real_test"], 3), "| acc sinteticos", round(abl["linear_probe"]["acc_synthetic"], 3),
              "| por patron", {c: round(v, 2) for c, v in abl["linear_probe"]["per_class_acc_synthetic"].items()})
    (OUT / "results" / "ablations.json").write_text(json.dumps(abl, indent=2))
    return abl

ABLATIONS = run_ablations() if CFG["RUN_ABLATIONS"] else print("Experimentos adicionales desactivados (CFG['RUN_ABLATIONS']=False).")
''')

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python", "file_extension": ".py", "mimetype": "text/x-python", "pygments_lexer": "ipython3"}, "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
_known = set(re.findall(r'^    "([A-Z_0-9]+)":', CELLS[0].split("# __OVERRIDES__")[0], flags=re.M))
_bad = sorted(set(OVERRIDES) - _known)
if _bad:
    sys.exit(f"--set: claves que no existen en CFG: {', '.join(_bad)}")
CELLS[0] = CELLS[0].replace("# __OVERRIDES__\n", f"CFG.update({OVERRIDES!r})   # variante de esta ejecucion\n" if OVERRIDES else "")
Path(ARGS.out or ".").resolve().parent.mkdir(parents=True, exist_ok=True) if ARGS.out else None
nb.cells = [nbf.v4.new_markdown_cell(MD)] + [nbf.v4.new_code_cell(c.strip("\n")) for c in CELLS]
for i, c in enumerate(nb.cells):
    c["id"] = f"celda-{i:02d}"  # ids fijos: regenerar el notebook no produce diferencias en git
out = ARGS.out or str(Path(__file__).resolve().parent.parent / "LUAD_generative_patches.ipynb")
nbf.write(nb, out)
print("escrito", out, "con", len(nb.cells), "celdas")
