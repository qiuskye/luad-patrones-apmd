# Cómo se hizo cada ejecución del informe

Este documento es para quien quiera repetir un experimento concreto. Para una primera lectura basta el
[README](../README.md). Todas las órdenes se lanzan desde la raíz del repositorio.

## 1. Las ejecuciones del informe

Cada experimento es una variante del mismo notebook, generada con `--set` (antes, `mkdir -p work`):

Desde el 8 de diciembre el notebook evalúa por defecto con el punto entregado (`AUTOGUIDANCE_MINUTES=12.0` y
`FINAL_POINT=(1.25, 1.0, True, {'solver': 'sde'})`). Las ejecuciones de esta tabla son anteriores y dejaban que el
barrido eligiera el punto: para repetirlas tal cual hay que añadir `--set FINAL_POINT=None` (y
`--set AUTOGUIDANCE_MINUTES=0.0` en las que no lo fijan).

| experimento | orden |
|---|---|
| Modelo entregado (UNet + FM, 390 min) | `python tools/make_notebook.py` |
| Su evaluación completa: barrido de guía, autoguidance, utilidad y ablaciones | `python tools/make_notebook.py --set RUN_PILOT=False --set RUN_ABLATIONS=True --set AUTOGUIDANCE_MINUTES=12.0 --set "PREV_OUTPUT='auto'" --out work/unet_eval.ipynb` |
| DiT + FM + REPA (390 min) | `python tools/make_notebook.py --set "MODEL='dit'" --set REPA=True --set DIT_BLOCK_LABEL_DROPOUT=True --set RUN_PILOT=False --out work/repa.ipynb` |
| Control DiT + FM sin REPA | igual que el anterior con `--set REPA=False --set FULL_MAX_STEPS=54000` |
| Piloto de seis configuraciones | `python tools/make_notebook.py --set "MODEL='dit'" --set REPA=True --set DIT_BLOCK_LABEL_DROPOUT=True --set RUN_UTILITY=False --set FULL_MINUTES=1.0 --set "GUIDANCE_SWEEP=()" --set EVAL_GEN_PER_CLASS=200 --set "PILOT_EXTRA_ARMS=(('dit_fm_sin_dropout','dit','fm',False,False),('dit_fm_repa','dit','fm',True,True))" --out work/piloto.ipynb` |

| Puntos de muestreo con N completo (tabla 3 del informe) | `python tools/make_notebook.py --set RUN_PILOT=False --set RUN_UTILITY=False --set RUN_ABLATIONS=False --set "GUIDANCE_SWEEP=()" --set AUTOGUIDANCE_MINUTES=12.0 --set OP_GEN_PER_CLASS=1000 --set "PREV_OUTPUT='auto'" --set "OPERATING_POINTS=(('auto1.25',1.25,1.0,True),('auto1.5',1.5,1.0,True),('cfg2.0_t0.75',2.0,0.75,False),('cfg1.5_t0.75',1.5,0.75,False))" --out work/puntos.ipynb` |

Cada punto de `OPERATING_POINTS` es `(nombre, escala, t_max, usa_autoguidance)` y admite un quinto elemento con
opciones del muestreador: `{"solver": "sde", "sde_noise": 1.0}` (Euler–Maruyama en vez de la EDO),
`{"cads": (0.3, 0.9, 0.15)}` (ruido en el embedding de clase al principio de la trayectoria) y
`{"decoder": "base"}` o `{"decoder": 0.9}` (decoder original, o mezcla de pesos de los dos decoders) y
`{"seed": 1}` (otra semilla, para repetir un punto). El resultado se escribe en `results/operating_points.json`,
junto con la precision y el recall entre dos mitades de reales. Las imágenes de cada punto se borran al evaluarlo;
con `OP_KEEP_IMAGES=True` se conservan en `work/op/<nombre>` (hacen falta para `tools/coherencia_etiqueta.py`).
`FINAL_POINT=(escala, t_max, usa_autoguidance)` fija a mano el punto de la evaluación final y de la galería, y
`LR_DECAY_START` activa un decaimiento coseno de la tasa de aprendizaje a partir de ese paso. `DECODE_FP16=True`
decodifica el VAE en FP16 al generar (2,5 veces más rápido en la T4; por defecto FP32, que es lo usado en el informe). Una ejecución de este
tipo vuelve a escribir `final_metrics.json` y la galería en su propia salida; las cifras del modelo entregado son las
de `results/` de este repositorio.

`experimentos/LUAD_afinado_colab.ipynb` es la variante para Google Colab que continúa el entrenamiento entregado de
54 742 a 85 000 pasos con la tasa de aprendizaje bajando en coseno (`LR_DECAY_START`): descarga los datos de Zenodo y
el estado del entrenamiento de la release, y guarda la salida en Drive.

`PREV_OUTPUT='auto'` hace que un notebook de Kaggle continúe a partir de la salida de otro (se le pasa como fuente
con `K_SOURCES` en `tools/kaggle_run.sh`), para separar el entrenamiento largo de la evaluación sin pasar de las
12 horas por sesión. El entrenamiento y la evaluación del modelo entregado se hicieron así, en dos sesiones.

Dos notas para quien lo repita: el entrenamiento se corta por tiempo (`FULL_MINUTES`), así que el número exacto de
pasos depende de la GPU (para repetir los mismos pasos que nosotros, `--set FULL_MAX_STEPS=54742 --set FULL_MINUTES=9999`);
y el control sin REPA se ejecutó en un Mac (MPS) y quedó incompleto, con su curva parcial
en `results/control_dit_mac/`.

## 2. Diagnósticos aparte

Varios scripts pequeños, fuera del notebook, que solo necesitan los parches ya extraídos o ni eso:

```bash
# precision/recall entre reales segun N, recall por patron, cobertura por ROI, color, suelo de FID segun N
python tools/diagnostico_recall.py <carpeta_reales> <carpeta_galeria> results/diagnostico_recall.json
# cuanta precision y recall se pierden solo por pasar por el VAE, con cada decoder y con mezclas de los dos
python tools/diagnostico_vae.py <carpeta_reales> results/diagnostico_vae.json 2000
# que fraccion de los sinteticos de una carpeta reconoce como su patron una sonda lineal sobre Phikon-v2
python tools/coherencia_etiqueta.py <carpeta_reales> <carpeta_sinteticos> results/coherencia_etiqueta_<punto>.json
# lo mismo con 10 particiones, por patron y por grado, mas utilidad para un clasificador y cobertura de los reales
python tools/analisis_utilidad.py <carpeta_reales> results/analisis_utilidad.json <cache> guia3=<carpeta> autoguidance=<carpeta> ruido_etiqueta=<carpeta>
# figura de recall frente a fidelidad a la etiqueta
python tools/fig_recall_etiqueta.py
# desglose de tiempos en la GPU (paso de entrenamiento, FP16/FP32, lote, decoder); no necesita datos
python tools/profiling_t4.py results/profiling_t4.json
# comprueba que decodificar el VAE en FP16 da las mismas imagenes que en FP32
python tools/validar_fp16.py <salida>/latents/latents_p256_aug8_idx.pt results/validacion_fp16.json
```

Las carpetas tienen una subcarpeta por patrón (`work/real_eval` la crea el notebook; la galería está en la release).

## 3. Figuras e informe

```bash
python tools/make_figures.py --run "UNet + FM=results" --run "DiT + FM + REPA=results/repa" \
    --run "DiT + FM (control, parcial)=results/control_dit_mac" --out docs/figures
python tools/make_grid.py <carpeta_parches_reales> <carpeta_galeria> docs/figures/fig_real_vs_sintetico.png
pip install xhtml2pdf markdown pypdf && python tools/build_pdf.py
```

## Muestreo estocástico sobre autoguidance (7 de diciembre)

El punto con recall 0,66 usa el mismo modelo y el mismo modelo guía, cambiando solo el integrador:

```bash
python tools/make_notebook.py --set RUN_PILOT=False --set "GUIDANCE_SWEEP=()" --set AUTOGUIDANCE_MINUTES=12.0 \
  --set "FINAL_POINT=(1.25, 1.0, True, {'solver': 'sde'})" --set PREV_OUTPUT="'auto'" --out work/LUAD_sde.ipynb
```

- `results/confirmacion_sde_mac/operating_points.json`: dos semillas con 2 790 sintéticos (recall 0,665 y 0,657).
- `results/confirmacion_sde_mac/cribado_operating_points.json`: las nueve variantes probadas antes con unas 1 000
  imágenes (guía combinada `cfg_extra`, decoder mezclado, ruido inicial `noise_scale`, muestreo estocástico).
- `results/barrido_cads_mac/operating_points.json`: ruido en la etiqueta con 0,10 y 0,05, y otra semilla de 0,15.
- `results/evaluacion_autoguidance_mac/`: evaluación completa (utilidad, memorización, solvers) con autoguidance.
- `results/analisis_utilidad.json` incluye todos estos conjuntos (fidelidad a la etiqueta, utilidad y cobertura).

