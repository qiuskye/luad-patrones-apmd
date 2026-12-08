# Generación de parches histológicos de adenocarcinoma pulmonar (LUAD)

Trabajo de la asignatura **Aceleradores (APMD)**, ejercicio «Patrones histopatológicos en LUAD».

**En una frase:** entrenamos desde cero, en una GPU T4 gratuita, un modelo que dibuja parches de tejido pulmonar
teñido con H&E (256×256 px) del patrón de crecimiento que se le pida: **lepídico, acinar, papilar, micropapilar o
sólido**.

![Parches reales y sintéticos](docs/figures/fig_real_vs_sintetico.png)

*Parches reales (izquierda) y generados por el modelo (derecha), elegidos al azar, una fila por patrón.*

## Lo más importante, en medio minuto

| | |
|---|---|
| **Qué entregamos** | Un notebook que hace todo el recorrido (datos → modelo → métricas), el modelo entrenado, una galería de 1 000 parches generados y un informe de 6 páginas. |
| **Con qué presupuesto** | 7 135 parches y una GPU T4 gratuita: 6,5 horas de entrenamiento, unas 30 horas de T4 en total contando todos los experimentos. |
| **Objetivos del enunciado** | Se cumplen **los cuatro**: FID 15,2 (< 25), precision 0,79 (> 0,75), recall 0,66 (> 0,65) y DCR 1,02 (≈ 1). El de recall, por poco: 0,665, 0,657 y 0,671 en tres repeticiones. |
| **El hallazgo principal** | La forma habitual de generar (guía clásica) produce parches *más típicos que los reales*: un clasificador los reconoce el 97 % de las veces, cuando en parches reales acierta el 89 %. Por eso cubren poca variedad. Con otra forma de generar (*autoguidance*) los parches se reconocen igual que los reales (89 %), cubren tres veces más variedad y, usados para entrenar un clasificador, lo mejoran casi el doble. |
| **Cómo llegamos al cuarto objetivo** | Con *autoguidance* el recall se quedaba en 0,64. Cambiando solo el integrador del muestreo por uno estocástico (`solver='sde'`: en cada paso se quita ruido y se añade un poco de ruido nuevo), con el mismo modelo, sube a 0,66 sin empeorar el FID y con parches que se siguen reconociendo como los reales (88,5 %). Esa es la galería que entregamos. Otra variante (ruido en la etiqueta) llega al mismo recall, pero sus parches se reconocen peor que los reales (85 %) y el FID empeora 3 puntos; la descartamos. |
| **Lo que medimos y no pedía el enunciado** | Qué valores dan las métricas con datos reales (el recall entre parches reales es 0,80, no 1), si los parches sirven para entrenar un clasificador, si se respeta el grado clínico y dónde se va el tiempo en la GPU. |
| **Cómo comprobar que funciona** | Una prueba de 5 minutos en CPU, sin datos, recorre todo el código (más abajo). |

## Qué se entrega en Moodle y qué hay además en GitHub

El zip de Moodle es una copia de este repositorio (<https://github.com/qiuskye/luad-patrones-apmd>) con todo lo
necesario para ejecutar y probar el código. Lo que no cabe en un zip pequeño está en GitHub.

| | zip de Moodle | repositorio de GitHub | release `modelo-v1` de GitHub |
|---|---|---|---|
| Código principal: `LUAD_generative_patches.ipynb` (y el mismo código como `LUAD_generative_patches.py`, ya convertido) | sí | sí (el `.py` se obtiene con una orden, ver abajo) | – |
| `requirements.txt`, `tools/` (generador del notebook y scripts de comprobación) y `experimentos/` | sí | sí | – |
| Informe de 6 páginas, este README y `docs/reproducir.md` | sí | sí | – |
| `results/`: todas las cifras en JSON y las figuras | sí | sí | copia en `results.zip` |
| Modelo entrenado (159 MB) | no | no | `generator_unet_fm_ema.zip` |
| Galería de 1 000 parches generados (130 MB) | no | no | `gallery_unet_fm.zip` |
| Galerías de comparación, transformer, modelo de 85 000 pasos y estado completo del entrenamiento (1,7 GB) | no | no | resto de archivos (tabla [más abajo](#modelo-entrenado-y-galería)) |
| Historial de cambios | no | sí | – |
| Datos de ANORAK (`trainset.zip`) | no | no | no: son los del enunciado |

En resumen: **con el zip se puede leer, ejecutar y probar todo el código**; **GitHub añade el modelo ya entrenado, la
galería y los pesos de los experimentos**, para no tener que entrenar 6,5 horas antes de ver un resultado.

## Por dónde empezar

| si quiere… | vaya a… |
|---|---|
| leer qué hicimos y qué salió | [`docs/informe_final.pdf`](docs/informe_final.pdf) (6 páginas) |
| ver el código | [`LUAD_generative_patches.ipynb`](LUAD_generative_patches.ipynb): un solo notebook que lo hace todo |
| comprobar en 5 minutos que el código funciona | apartado [Prueba rápida](#1-prueba-rápida-sin-gpu-y-sin-datos-unos-5-minutos) de este README |
| repetir el entrenamiento completo | apartado [Ejecución completa](#2-ejecución-completa-gpu-t4-unas-8-horas) |
| repetir un experimento concreto del informe | [`docs/reproducir.md`](docs/reproducir.md) |
| saber qué va en el zip de Moodle y qué hay solo en GitHub | apartado anterior |
| ver qué hicimos además de lo pedido | apartado [Lo que hicimos además de lo pedido](#lo-que-hicimos-además-de-lo-pedido) |
| ver las cifras tal como salieron | carpeta [`results/`](results/) (archivos JSON) |

## Qué hace el código, paso a paso

Todo está en el notebook, en este orden:

| paso | qué hace | por qué |
|---|---|---|
| 1. Recortar parches | Recorre las 731 regiones anotadas de ANORAK y se queda con los recortes de 256 px en los que casi todo el tumor es de un solo patrón. Salen **7 135 parches**. | El modelo necesita ejemplos «puros» de cada patrón. |
| 2. Comprimir | Pasa cada parche por un autoencoder ya entrenado (el de Stable Diffusion), que lo convierte en una imagen pequeña de 32×32 con 4 canales. Se hace una sola vez y se guarda. | Entrenar sobre la versión comprimida es mucho más rápido que sobre píxeles: es la decisión que más acelera. |
| 3. Piloto | Entrena 12 minutos cada una de cuatro combinaciones (dos redes × dos formas de entrenar) y las compara. | Elegir con datos, a igual tiempo de GPU, qué merece el entrenamiento largo. |
| 4. Entrenamiento | Entrena 6,5 horas la combinación ganadora. Guarda un punto de control cada 10 minutos y, si la sesión se corta, continúa donde iba. | El presupuesto es una T4 gratuita con sesiones limitadas. |
| 5. Generar | Pide al modelo parches de cada patrón y los descomprime a imagen. | Es el resultado: la galería. |
| 6. Evaluar | Calcula las métricas del enunciado comparando los parches generados con los reales. | Saber si se cumplen los objetivos. |
| 7. Comprobaciones extra | Mira si los parches generados sirven para entrenar un clasificador, si el modelo copia parches reales, y cuánto tarda cada parte. | Utilidad, memorización y *profiling*. |

El modelo que entregamos es una red convolucional de tipo **UNet** (42,9 millones de parámetros) entrenada con
***flow matching***, la técnica que usan los generadores de imagen actuales (Stable Diffusion 3, FLUX). La otra red
que probamos es un transformer (**DiT**), que con tan pocos datos salió peor.

## Resultados frente a los objetivos del enunciado

Métricas con 2 790 parches generados frente a los 7 135 reales (media de tres ejecuciones con semillas distintas):

| métrica | qué mide | obtenido | objetivo | ¿se cumple? |
|---|---|---|---|---|
| FID | parecido global entre generados y reales (menor es mejor) | **15,2** | < 25 | sí |
| precision | fracción de generados que parecen reales | **0,79** | > 0,75 | sí |
| recall | fracción de la variedad real que el modelo llega a cubrir | **0,66** | > 0,65 | sí, por poco (0,665, 0,657 y 0,671) |
| DCR | si copia parches de entrenamiento (1 = no copia) | **1,02** | ≈ 1 | sí |

Se cumplen **los cuatro objetivos**. Al recall le dedicamos buena parte del trabajo, comparando cuatro formas
de generar con el mismo modelo:

| forma de generar | FID | precision | recall | patrón correcto | grado correcto | mejora de un clasificador |
|---|---|---|---|---|---|---|
| guía clásica (la que eligió nuestra primera búsqueda) | 17,2 | 0,81 | 0,585 | 97 % | 98 % | +1,0 |
| *autoguidance*, 2 repeticiones | 15,6 | 0,80 | 0,64 | 89 % | 93 % | **+1,9** |
| ***autoguidance* + muestreo estocástico (la que entregamos)**, 3 repeticiones | **15,2** | 0,79 | **0,66** | 89 % | 94 % | +1,5 |
| *autoguidance* + ruido en la etiqueta, 4 repeticiones | 18,4 | 0,78 | 0,66 ± 0,02 | 85 % | 90 % | +1,9 |
| *referencia: parches reales* | – | 0,78 | 0,80 | 89 % | 95 % | – |

![Recall frente a fidelidad a la etiqueta](docs/figures/fig_recall_vs_etiqueta.png)

*Cada punto es una forma de generar con el mismo modelo. Hacia la derecha hay más variedad; hacia arriba, más parches
que un clasificador reconoce como el patrón pedido. La banda gris es lo que ese clasificador acierta con parches reales.*

Cómo leer la tabla:

- **Patrón correcto** es el porcentaje de parches que un clasificador entrenado solo con parches reales reconoce
  como el patrón pedido; **grado correcto**, lo mismo pero contando solo si acierta el grado clínico (lepídico = 1;
  acinar y papilar = 2; micropapilar y sólido = 3). En la fila de referencia es lo que ese clasificador acierta con
  parches reales que no ha visto. Media de 10 repartos distintos de los datos.
- **Mejora de un clasificador** son los puntos de F1 que gana ese clasificador en parches reales de test al añadir
  200 parches generados por patrón a su entrenamiento.

Lo que encontramos:

- **La guía clásica genera parches «de libro».** Se reconocen mejor que los propios parches reales (97 % frente a
  89 %), y precisamente por eso cubren poca variedad y ayudan menos a un clasificador.
- ***Autoguidance* genera parches tan reconocibles como los reales**, con los mismos errores (el acinar se confunde
  con el papilar un 11 % de las veces; en reales, un 12 %). Cubre tres veces más parches reales y es más útil.
- **El muestreo estocástico da el recall que faltaba sin pagar nada a cambio:** misma fidelidad a la etiqueta que los
  reales, mismo FID y una utilidad parecida (con 500 parches por patrón, +2,2 puntos con y sin él).
- **El ruido en la etiqueta llega al mismo recall, pero se pasa:** sus parches se reconocen peor que los reales.
- **El recall tiene techo.** Comparando parches reales con otros parches reales la misma métrica da 0,80, no 1. Y solo
  por comprimir y descomprimir parches reales, sin generar nada, baja a 0,76.

**¿Y entrenando más?** Como última prueba continuamos el entrenamiento del modelo entregado de 54 742 a 85 000 pasos,
bajando la tasa de aprendizaje poco a poco (unas 3,6 horas más de GPU; `experimentos/LUAD_afinado_colab.ipynb`).
Con la misma forma de generar:

| modelo | FID | precision | recall | patrón correcto | mejora de un clasificador |
|---|---|---|---|---|---|
| entregado (54 742 pasos), 3 repeticiones | 15,2 | 0,79 | 0,66 | 89 % | +1,5 |
| pesos del paso 57 000 (los que elige la regla automática del notebook) | 15,3 | 0,80 | 0,675 | – | – |
| pesos del paso 85 000 (final) | **15,0** | 0,79 | **0,68** | 89 % | +1,9 |

Entrenar más mejora un poco todas las medidas sin que los parches se vuelvan menos reconocibles ni haya señal de
copia (DCR 1,02). Es una sola repetición y la mejora es pequeña, así que **el modelo entregado no cambia**; los pesos
del paso 85 000 están en la release (`generator_unet_fm_ema_85000pasos.zip`) y las cifras en
`results/entrenamiento_adicional/`. Un detalle útil: la medida rápida de seguimiento (200 imágenes) decía que el
modelo no mejoraba, y la evaluación completa dice que sí; es otra muestra de que con pocas imágenes no se puede decidir.

Otros resultados (todos explicados en el informe):

| pregunta | respuesta |
|---|---|
| ¿Qué red y qué entrenamiento funcionan mejor con pocos datos? | La UNet con *flow matching*. Llega en 63 minutos a la calidad que el transformer alcanza en 259. |
| ¿Sirven los parches generados para entrenar un clasificador? | Como aumento general sí, en todas las pruebas. Para suplir un patrón escaso (micropapilar) ayudan poco: +5 puntos de recall con un clasificador sobre un modelo de patología ya entrenado, y un resultado inestable (ninguna mejora en una ejecución, mejora clara en otras dos) con una red entrenada desde cero. |
| ¿Copia el modelo los parches de entrenamiento? | No encontramos copias. |
| ¿Dónde se va el tiempo? (*profiling* en T4) | Entrenar: 158 imágenes/s y 7,2 GB de memoria; la precisión mixta (FP16) casi duplica la velocidad. Generar: 2,8 imágenes/s, y la mitad de ese tiempo es descomprimir, no la red; descomprimir en FP16 es 2,5 veces más rápido (opción `DECODE_FP16`). |

![Curvas de entrenamiento](docs/figures/fig_curvas_kid.png)

## Lo que pide el enunciado y dónde está

**Entregables**

| entregable del enunciado | dónde está |
|---|---|
| 1. Repositorio / notebook reproducible, con semilla fija | [`LUAD_generative_patches.ipynb`](LUAD_generative_patches.ipynb), `SEED = 1234`; prueba rápida y órdenes en este README y en [`docs/reproducir.md`](docs/reproducir.md) |
| 2. Checkpoints entrenados | [release `modelo-v1`](https://github.com/qiuskye/luad-patrones-apmd/releases/tag/modelo-v1): `generator_unet_fm_ema.zip` |
| 3. Galería: 200 parches por patrón (1 000 imágenes) | release `modelo-v1`: `gallery_unet_fm.zip` |
| 4. Informe técnico (4–6 páginas) con tabla y análisis crítico | [`docs/informe_final.pdf`](docs/informe_final.pdf), 6 páginas |

**Métricas** (calculadas como indica el enunciado: `cleanfid` en modo `clean`, `prdc` con `nearest_k=5`, vecino más cercano para el DCR)

| métrica del enunciado | dónde verla | cifras en |
|---|---|---|
| 1. FID global y por patrón | informe, tablas 3 y 4 | `results/evaluacion_sde_mac/final_metrics.json` (`fid`, `per_class`) |
| 2. Precision | informe, tabla 3 | el mismo archivo (`precision`) y `results/confirmacion_sde_mac/operating_points.json` (otras dos semillas) |
| 3. Recall | informe, tabla 3 y apartado 5.3 | los mismos (`recall`), más `results/diagnostico_recall.json` |
| 4. DCR relativo (no memorización) | informe, tabla 3 y apartado 5.6 | `results/evaluacion_sde_mac/final_metrics.json` (`dcr_ratio`) y `ablations.json` de esa carpeta |
| Utilidad diagnóstica | informe, apartado 5.6 | `results/evaluacion_sde_mac/diagnostic_utility.json`, `results/analisis_utilidad.json` |

***Profiling* y aceleración en GPU**

| lo que pide el enunciado | qué hicimos | dónde |
|---|---|---|
| Imágenes por segundo al generar, en la GPU de test | 2,8 / 3,7 / 4,7 img/s con 50 / 25 / 10 pasos en una T4 | informe 5.7; `results/final_metrics.json` (`profile`) |
| Menos pasos con solvers rápidos | Heun con 10 pasos iguala a Euler con 50 | informe 5.5; `results/ablations.json` |
| Memoria pico al entrenar y al generar (`max_memory_allocated`) | 7,2 GB y 6,9 GB: cabe en 16 GB | informe 5.7; `results/final_metrics.json` (`profile`) |
| Precisión mixta (FP16) | usada al entrenar; casi duplica la velocidad frente a FP32 | informe 5.7; `results/profiling_t4.json` |
| Acumulación de gradiente | implementada (`GRAD_ACCUM`); no hizo falta porque el lote de 64 cabe en memoria | notebook |
| EMA de los pesos | usada; el modelo entregado son los pesos EMA | notebook |

### Lo que hicimos además de lo pedido

| añadido | para qué sirve | dónde |
|---|---|---|
| Referencias con datos reales para cada métrica (FID, precision y recall entre parches reales; y tras pasar solo por el autoencoder) | saber qué valor es alcanzable: el recall entre reales es 0,80, no 1 | informe 5.1 y 5.3; `results/operating_points.json`, `results/diagnostico_vae.json` |
| Comparación a igual tiempo de GPU de dos redes y dos formas de entrenar (piloto) | elegir el modelo con datos | informe 5.2; `results/pilot_results.json`, `results/piloto/` |
| Transformer alineado con un modelo de patología (REPA) y su control | comprobar si acelera el entrenamiento: por paso sí, por minuto no | informe 5.4; `results/repa/`, `results/control_dit_mac/` |
| Cuatro formas de generar con el mismo modelo (guía clásica, *autoguidance*, muestreo estocástico, ruido en la etiqueta) | es lo que lleva el recall por encima del objetivo | informe 5.3; `results/confirmacion_sde_mac/`, `results/evaluacion_sde_mac/`, `results/barrido_cads_mac/` |
| «Patrón correcto» y «grado correcto» de los parches generados | comprobar que cada parche es del patrón que se pidió | informe 5.3; `results/analisis_utilidad.json` |
| Utilidad para entrenar un clasificador, también con micropapilar escaso | la motivación clínica del ejercicio | informe 5.6; `results/analisis_utilidad.json`, `results/evaluacion_sde_mac/` |
| Búsqueda de copias parche a parche | completar el DCR | informe 5.6; `results/evaluacion_sde_mac/ablations.json` |
| Distancia con un modelo de patología (Phikon-v2), además de la de Inception | Inception no está entrenado con histología | informe, tabla 3 |
| Repeticiones con semillas distintas de los puntos importantes | no fiarse de una sola medida | informe, tabla 3; `results/replica_*`, `results/confirmacion_sde_mac/` |
| Desglose de tiempos en la T4 y descompresión en FP16 | saber dónde se va el tiempo | informe 5.7; `results/profiling_t4.json`, `results/validacion_fp16.json` |
| Entrenamiento continuado hasta 85 000 pasos | ver si entrenar más ayuda (un poco) | este README; `results/entrenamiento_adicional/` |

**Tabla resumen** (la misma evaluación para todas las opciones; FID por patrón con 1 000 parches generados de cada uno)

| | FID global | FID por patrón (lepídico / acinar / papilar / micropapilar / sólido) | precision | recall | DCR | img/s al entrenar | memoria (GB) |
|---|---|---|---|---|---|---|---|
| UNet, guía clásica | 17,2 | 33,2 / 33,5 / 30,3 / 44,1 / 25,6 | 0,81 | 0,585 | 1,02 | 158 | 7,2 |
| UNet, *autoguidance* | 15,4 | 27,2 / 27,5 / 26,5 / 36,6 / 24,7 | 0,80 | 0,64 | 1,02 | 158 | 7,2 |
| **UNet, *autoguidance* + muestreo estocástico (entregada)** | **15,2** | **26,6 / 27,6 / 26,9 / 35,6 / 24,3** | 0,79 | **0,66** | 1,02 | 158 | 7,2 |
| DiT + REPA | 21,2 | 39,4 / 36,0 / 33,9 / 45,7 / 31,6 | 0,81 | 0,54 | 1,02 | 155 | 8,5 |
| *suelo: reales frente a reales* | 6,7 | 27,8 / 24,0 / 28,3 / 39,2 / 14,0 | 0,78 | 0,80 | 1 | – | – |
| objetivo del enunciado | < 25 | – | > 0,75 | > 0,65 | ≈ 1 | – | < 16 |

El FID por patrón sale más alto que el global porque se calcula con menos imágenes, y con pocas imágenes el FID
sube aunque los dos conjuntos sean iguales: por eso damos al lado el «suelo», que es el FID entre dos mitades de los
parches reales de ese patrón.

## Cómo ejecutarlo

El notebook tiene una sola celda de texto y el resto es código normal de Python, sin órdenes especiales de Jupyter,
así que también se puede ejecutar como script (`jupyter nbconvert --to script LUAD_generative_patches.ipynb`).
Todas las opciones están en un diccionario `CFG` al principio; no hay que tocar nada más.

### 1. Prueba rápida (sin GPU y sin datos, unos 5 minutos)

Recorre todos los pasos con imágenes inventadas y modelos diminutos. No da resultados con sentido: sirve para
comprobar que el código funciona de principio a fin.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to script LUAD_generative_patches.ipynb
sed -i.bak 's/"SMOKE_TEST": False/"SMOKE_TEST": True/' LUAD_generative_patches.py
python LUAD_generative_patches.py
rm LUAD_generative_patches.py LUAD_generative_patches.py.bak
```

Tiene que acabar sin errores y haber impreso la tabla `RESULTADOS FINALES`. En un Mac con Apple Silicon conviene
forzar la CPU: `LUAD_DEVICE=cpu python LUAD_generative_patches.py`.

### 2. Ejecución completa (GPU T4, unas 8 horas)

Hace falta `trainset.zip`, el archivo de datos de ANORAK del enunciado (no se incluye en el repositorio).

| dónde | qué hay que hacer |
|---|---|
| Kaggle | Subir `trainset.zip` como *dataset* privado, añadirlo al notebook, activar GPU T4 e internet y ejecutar todo. |
| Google Colab | Subir `trainset.zip` a Drive, poner su ruta en `CFG["DATA_PATH"]` y ejecutar todo. |
| Ordenador propio con GPU | Dejar `trainset.zip` junto al notebook y ejecutarlo; escribe en `./work` y `./output_local`. |

Con la configuración por defecto hace el piloto (48 min), entrena 390 min el modelo ganador, entrena 12 min el
modelo guía de *autoguidance* y evalúa con la forma de generar entregada (`CFG["FINAL_POINT"]`: *autoguidance* 1,25
con muestreo estocástico). Si la
sesión se corta, en Colab o en local basta volver a ejecutar; en Kaggle hay que pasarle la salida anterior (está
explicado en [`docs/reproducir.md`](docs/reproducir.md)). Las semillas son fijas (`SEED = 1234`).

### 3. Solo generar parches con el modelo ya entrenado

Para ver parches sin entrenar nada: descargar de la release `generator_unet_fm_ema.zip` (o directamente la galería,
`gallery_unet_fm.zip`). El modelo se carga como se indica en [Modelo entrenado y galería](#modelo-entrenado-y-galería).
Para repetir la evaluación entregada sin reentrenar se usa `estado_entrenamiento_unet_fm.zip` como salida anterior
(`PREV_OUTPUT`), como hace `experimentos/LUAD_afinado_colab.ipynb`.

### 4. Scripts de comprobación (`tools/`)

Todos se lanzan desde la raíz del repositorio. Los que comparan imágenes necesitan la carpeta de parches reales que
el notebook deja en `work/real_eval` y una carpeta de parches generados (por ejemplo, la galería descomprimida).

| script | qué hace | orden |
|---|---|---|
| `make_notebook.py` | genera el notebook; con `--set CLAVE=VALOR` genera una variante | `python tools/make_notebook.py` |
| `analisis_utilidad.py` | «patrón correcto», «grado correcto», utilidad y cobertura con 10 repartos | `python tools/analisis_utilidad.py work/real_eval salida.json cache nombre=carpeta_generados` |
| `coherencia_etiqueta.py` | «patrón correcto» con un solo reparto (rápido) | `python tools/coherencia_etiqueta.py work/real_eval carpeta_generados salida.json` |
| `diagnostico_recall.py` | precision y recall entre parches reales, recall por patrón, color | `python tools/diagnostico_recall.py work/real_eval carpeta_generados salida.json` |
| `diagnostico_vae.py` | cuánto se pierde solo por comprimir y descomprimir | `python tools/diagnostico_vae.py work/real_eval salida.json 2000` |
| `profiling_t4.py` | desglose de tiempos y memoria del modelo (pensado para una T4) | `python tools/profiling_t4.py salida.json` |
| `validar_fp16.py` | comprueba que descomprimir en FP16 da las mismas imágenes | `python tools/validar_fp16.py latentes.pt salida.json` (los latentes están en `output_local/latents/`) |
| `make_figures.py`, `fig_recall_etiqueta.py`, `make_grid.py` | figuras del informe a partir de `results/` | `python tools/make_figures.py --run "UNet + FM=results" --out docs/figures`; `python tools/fig_recall_etiqueta.py`; `python tools/make_grid.py work/real_eval carpeta_generados salida.png` |
| `build_pdf.py` | genera el PDF del informe a partir de `docs/informe_final.md` | `python tools/build_pdf.py` |
| `kaggle_run.sh` | lanza el notebook en Kaggle desde la terminal | ver `docs/reproducir.md` |

### 5. Experimentos concretos del informe

Cada experimento es el mismo notebook con alguna opción de `CFG` cambiada. La orden exacta de cada uno, y los
scripts de diagnóstico aparte, están en [`docs/reproducir.md`](docs/reproducir.md).

## Modelo entrenado y galería

Los archivos grandes no caben en git y están en la [release `modelo-v1`](https://github.com/qiuskye/luad-patrones-apmd/releases/tag/modelo-v1):

| archivo | contenido |
|---|---|
| `generator_unet_fm_ema.zip` | el modelo entregado, listo para cargar |
| `gallery_unet_fm.zip` | galería entregada: 200 parches generados por patrón con *autoguidance* y muestreo estocástico |
| `gallery_unet_fm_autoguidance.zip` | la misma galería con *autoguidance* sin muestreo estocástico |
| `gallery_unet_fm_guia_clasica.zip` | la misma galería generada con la guía clásica, para comparar |
| `generator_unet_fm_ema_85000pasos.zip` | el mismo modelo entrenado hasta 85 000 pasos (experimento adicional, no es el entregado) |
| `generator_dit_fm_repa_ema.zip` | el transformer con el que se compara |
| `results.zip` | copia de las cifras |

```python
from diffusers import UNet2DModel
unet = UNet2DModel.from_pretrained("generator_unet_fm_ema")   # carpeta descomprimida
```

## Cómo está organizado el repositorio

```
.
├── LUAD_generative_patches.ipynb   # el notebook: todo el trabajo, de los datos a las métricas
├── README.md                       # este documento
├── requirements.txt                # librerías necesarias
├── docs/
│   ├── informe_final.pdf           # el informe (fuente en informe_final.md)
│   ├── reproducir.md               # orden exacta de cada experimento del informe
│   ├── analisis_dataset.md         # cómo es ANORAK: etiquetas y recuentos
│   └── figures/                    # figuras del informe
├── results/                        # las cifras, en JSON, tal como las escribió el notebook
│   ├── repa/                       # el transformer (DiT) con REPA
│   ├── piloto/                     # piloto de seis configuraciones
│   ├── control_dit_mac/            # transformer sin REPA (ejecución parcial)
│   ├── replica_cads_mac/           # repeticiones de autoguidance + ruido en la etiqueta
│   ├── replica_autoguidance_mac/   # repetición de autoguidance
│   ├── confirmacion_sde_mac/       # muestreo estocástico: cribado y dos semillas a tamaño completo
│   ├── evaluacion_sde_mac/         # evaluación completa del punto entregado (tercera semilla, utilidad, memorización)
│   ├── evaluacion_autoguidance_mac/ # la misma evaluación completa con autoguidance
│   └── entrenamiento_adicional/    # continuación del entrenamiento hasta 85 000 pasos
└── tools/                          # utilidades
    ├── make_notebook.py            # genera el notebook y sus variantes
    ├── make_figures.py, make_grid.py, build_pdf.py     # figuras e informe
    ├── diagnostico_recall.py, diagnostico_vae.py       # estudios sobre el recall
    ├── coherencia_etiqueta.py      # porcentaje de «patrón correcto» (un reparto)
    ├── analisis_utilidad.py        # patrón y grado correctos, utilidad y cobertura (10 repartos)
    ├── fig_recall_etiqueta.py      # figura de recall frente a «patrón correcto»
    ├── profiling_t4.py             # medición de tiempos en la GPU
    ├── validar_fp16.py             # comprueba que descomprimir en FP16 da las mismas imágenes
    └── kaggle_run.sh               # lanzar el notebook en Kaggle desde la terminal
```

Archivos principales de `results/`:

| archivo | qué contiene |
|---|---|
| `evaluacion_sde_mac/final_metrics.json` | **métricas de lo entregado** (*autoguidance* + muestreo estocástico), globales y por patrón |
| `final_metrics.json` | la primera evaluación del mismo modelo en la T4, con la guía clásica; de aquí sale el *profiling* |
| `operating_points.json`, `confirmacion_sde_mac/` | las distintas formas de generar, evaluadas con el conjunto grande |
| `analisis_utilidad.json` | patrón y grado correctos, utilidad para un clasificador y cobertura de cada forma de generar (10 repartos) |
| `coherencia_etiqueta_*.json` | «patrón correcto» con un solo reparto (primera medida) |
| `pilot_results.json` | el piloto de 12 minutos |
| `full_training.json` | curvas del entrenamiento largo |
| `diagnostic_utility.json`, `ablations.json` | utilidad para un clasificador, memorización y otras comprobaciones |
| `vae_floor.json`, `diagnostico_vae.json`, `diagnostico_recall.json` | cuánto se pierde al comprimir y qué da la métrica con datos reales |
| `profiling_t4.json`, `validacion_fp16.json` | desglose de tiempos en la T4 y comprobación de la descompresión en FP16 |
| `env_info.json` | versiones de las librerías con las que se ejecutó |

## Pequeño glosario

| término | significado |
|---|---|
| parche | recorte cuadrado de 256 px de una imagen de tejido |
| H&E | hematoxilina y eosina, la tinción habitual en anatomía patológica |
| latente | versión comprimida de un parche (32×32×4) sobre la que trabaja el modelo |
| VAE | el autoencoder que comprime y descomprime; lo usamos ya entrenado |
| UNet / DiT | las dos redes generadoras que comparamos: convolucional y transformer |
| *flow matching* / DDPM | las dos formas de entrenar un generador que comparamos |
| guía (*guidance*) | ajuste al generar que hace que el modelo siga más o menos la etiqueta pedida |
| *autoguidance*, CADS | dos variantes de la guía que dan más variedad; CADS es el «ruido en la etiqueta» |
| REPA | ayuda al transformer haciéndole imitar a un modelo de patología ya entrenado (Phikon-v2) |
| FID, KID | distancias entre el conjunto de generados y el de reales; menor es mejor |
| precision / recall | calidad (los generados parecen reales) / variedad (se cubre lo que hay en los reales) |
| DCR | distancia al parche real más cercano, relativa a la de parches reales no vistos; ≈ 1 indica que no copia |
| suelo real-vs-real | lo que da una métrica al comparar reales con reales: el mejor valor alcanzable |
| ROI | cada una de las 731 regiones anotadas de ANORAK |
| *profiling* | medir tiempo, memoria y uso de la GPU |

## Limitaciones

- El recall (0,66) supera el objetivo de 0,65 por poco: 0,657 en la peor de tres repeticiones.
- La comparación de solvers (Euler frente a Heun) es de la ecuación determinista; el muestreo estocástico entregado
  usa siempre 50 pasos.
- Las métricas comparan con los mismos parches con los que se entrenó; no hay un conjunto reservado.
- El generador ha visto los parches que luego sirven de test al clasificador del estudio de utilidad, así que esa
  mejora es optimista.
- La separación entre entrenamiento y test es por región (ROI), no por paciente.
- Ningún patólogo ha revisado los parches generados.

## Datos y referencias

**ANORAK** (Pan et al., *Nature Cancer* 2024; Zenodo 10016027, uso académico): 731 regiones H&E anotadas píxel a
píxel. Parches por patrón tras el recorte: sólido 2 555, acinar 1 638, papilar 1 202, lepídico 1 176 y micropapilar
564. Más detalle en [`docs/analisis_dataset.md`](docs/analisis_dataset.md).

Las 28 referencias completas están en el informe. Las más directas: Pan et al. 2024 (ANORAK); Lipman et al. 2023
(*flow matching*); Peebles y Xie 2023 (DiT); Esser et al. 2024 (Stable Diffusion 3); Yu et al. 2025 (REPA); Filiot
et al. 2024 (Phikon-v2); Karras et al. 2024 (*autoguidance*); Sadat et al. 2024 (CADS); Parmar et al. 2022 (clean-fid).
