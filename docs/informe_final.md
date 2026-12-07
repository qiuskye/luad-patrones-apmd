# Generación condicional de parches H&E de adenocarcinoma pulmonar en una GPU T4: qué arquitectura, qué decoder y cómo medirlo

**Anayang Rincón** · Aceleradores (APMD) · Diciembre de 2026

## Resumen

Entrenamos desde cero, en una sola GPU T4 gratuita y con 7 135 parches de ANORAK, un generador latente de parches H&E de 256 px condicionado por los cinco patrones de crecimiento del adenocarcinoma pulmonar. El modelo (UNet con flow matching, 6,5 h de entrenamiento), muestreado con autoguidance, alcanza **FID 15,6**, **precision 0,80**, **recall 0,64** y **DCR 1,02**: tres de los cuatro objetivos del enunciado, con el recall a 0,01 del cuarto. Sobre ese recall aportamos dos resultados. Primero, la guía clásica que eligió nuestro barrido inicial da recall 0,585 porque genera parches más típicos que los reales: una sonda de patología reconoce el patrón pedido en el 97 % de ellos, frente al 89 % en parches reales que no ha visto y en los de autoguidance, y como aumento de datos de un clasificador aportan la mitad (+1,0 frente a +1,9 puntos de F1). Segundo, añadir ruido en la etiqueta lleva el recall a 0,66 ± 0,02, pero baja esa fidelidad al 85 %, por debajo de los reales, así que no lo damos por cumplido. Para saber cuánto vale ese recall medimos la misma métrica entre parches reales: dos mitades de reales que no comparten ROI dan 0,80, y las reconstrucciones del VAE, sin generar nada, 0,76. Otros dos resultados nos parecen útiles: alinear un DiT con un encoder de patología (REPA) mejora la calidad por paso pero no por minuto de GPU, y los sintéticos mejoran un clasificador como aumento general, pero ayudan poco cuando falta micropapilar real.

## 1. Introducción

El adenocarcinoma pulmonar (LUAD) se gradúa por sus patrones de crecimiento. En el sistema de la IASLC [1] y en su versión simplificada [2], un tumor con predominio lepídico es de grado 1, uno con predominio acinar o papilar es de grado 2, y cualquier tumor con al menos un 20 % de patrones de alto grado pasa a grado 3. Las cinco clases de este trabajo son las de la gradación simplificada, donde el alto grado es sólido o micropapilar. El micropapilar es uno de los dos patrones de peor pronóstico y el más escaso en los conjuntos anotados, y el acuerdo entre patólogos al distinguir patrones es limitado [3, 4].

Generar parches sintéticos puros de cada patrón es una forma de rebalancear esos conjuntos. Los generadores de histología publicados (PathLDM [5], PixCell [6], CytoSyn [7]) se entrenan con millones de parches y cientos o miles de horas de GPU. En el otro extremo, el único trabajo que hemos encontrado sobre subtipos de LUAD con pocos datos [8] afina Stable Diffusion con LoRA y obtiene FID por subtipo de 75 a 152. No hemos encontrado ningún trabajo que genere los cinco patrones condicionados por clase a partir de ANORAK [9].

Nuestro presupuesto es el de la asignatura: unos 7 000 parches y una GPU T4 gratuita. Las contribuciones son:

1. Un pipeline reproducible, de las anotaciones por píxel de ANORAK a un generador latente condicionado por patrón, con las prácticas de aceleración del enunciado (FP16, EMA, latentes precalculados, checkpoints retomables).
2. Una comparación entre UNet y DiT y entre DDPM y flow matching a igual tiempo de GPU, y un entrenamiento largo de la UNet y de un DiT con REPA, con un control parcial sin REPA.
3. Un protocolo de evaluación en el que cada cifra lleva su tamaño de muestra y una referencia medida con datos reales: el suelo real-vs-real del FID y, para precision y recall, lo que dan dos mitades de reales y las reconstrucciones del VAE.

## 2. Datos

**ANORAK** [9] (Zenodo 10016027) contiene 731 regiones de interés H&E de 49 pacientes de la cohorte TRACERx, anotadas píxel a píxel por patólogos torácicos con siete etiquetas: otros, cribriforme, micropapilar, sólido, papilar, acinar y lepídico. La resolución es de unos 0,45 µm/px (×20). El 66 % de los píxeles anotados son «otros» (estroma, tejido normal, fondo) y el micropapilar solo el 1,2 %.

**Extracción de parches.** Recorremos cada ROI con ventanas de 256 px. Un parche se etiqueta con un patrón si (a) al menos el 30 % de sus píxeles son tumor, (b) al menos el 90 % de los píxeles de tumor son de ese patrón y (c) el cribriforme ocupa menos del 5 %. La pureza se mide solo sobre el tumor porque los patrones glandulares llevan estroma intercalado etiquetado como «otros». Se descartan además los parches con menos de un 60 % de tejido. El paso es de 256 px, y de 128 px para el micropapilar, que es el más escaso. Quedan **7 135 parches**: 2 555 de sólido (112 ROIs), 1 638 de acinar (194), 1 202 de papilar (134), 1 176 de lepídico (85) y 564 de micropapilar (75). El cribriforme se excluye porque el enunciado trabaja con cinco patrones.

## 3. Método

**Espacio latente.** Cada parche se codifica una sola vez con el VAE de Stable Diffusion (`sd-vae-ft-mse`, factor 8) a un tensor de 32×32×4, en sus ocho simetrías (giros de 90° y reflejos, válidos en histología porque el tejido no tiene orientación). El entrenamiento trabaja solo con esos 57 080 latentes. Para decodificar comparamos el decoder original con uno afinado en patología [10], que comparte el encoder (sección 5.1).

**Generadores.** (i) Una UNet con atención (`UNet2DModel`, canales 128/256/384, 42,9 M de parámetros) que recibe la clase sumada al embedding de tiempo. (ii) Un Diffusion Transformer [11] de 12 bloques y anchura 384 (35,2 M) con parches latentes de 2×2 y modulación adaLN-Zero. Los dos tienen un índice extra de «sin etiqueta» para classifier-free guidance [12].

**Objetivos.** Flow matching con interpolante lineal [13, 14], x_t = (1−t)·x0 + t·ε: la red predice la velocidad ε − x0, con el tiempo muestreado de una logit-normal como en Stable Diffusion 3 [15]. Como alternativa, DDPM [16] con predicción del ruido y muestreo DDIM.

**REPA.** Como variante del DiT probamos la alineación de representaciones [17]: además de la pérdida de flow matching, la salida del cuarto bloque se alinea por similitud coseno con los tokens que un encoder preentrenado extrae de la imagen limpia. Usamos Phikon-v2 [18], un modelo fundacional de patología cuya rejilla de 16×16 tokens coincide con la del DiT, con el proyector convolucional y la normalización espacial de iREPA [19].

**Entrenamiento.** AdamW (lr 2·10⁻⁴ constante tras 500 pasos de calentamiento, sin weight decay, recorte de gradiente a 1), lote de 64, precisión mixta FP16, EMA con calentamiento (el decaimiento efectivo al final es de unos 0,9997), dropout de etiqueta del 10 % y muestreo de clases con pesos proporcionales a frecuencia^−0,5. Cada 3 000 pasos se generan 200 parches y se calcula el KID para seguir la convergencia. Los checkpoints se guardan cada 10 minutos y el entrenamiento se retoma solo tras un corte.

**Muestreo.** Integración de la EDO de t = 1 a t = 0 con Euler (50 pasos) o Heun. Probamos tres formas de guía: classifier-free guidance, la misma guía limitada a un tramo de la trayectoria (intervalo de guía [20]) y autoguidance [21], que en vez de la rama sin etiqueta usa como referencia una versión peor del mismo modelo (la misma UNet entrenada solo 12 minutos).

## 4. Protocolo de evaluación

Todas las métricas de Inception usan clean-fid [22]. Los sintéticos se comparan con los 7 135 parches reales, que son los de entrenamiento: no hay un conjunto reservado, así que las métricas miden parecido a los datos vistos y la memorización se comprueba aparte. Como generamos el mismo número de parches por patrón y los reales están desbalanceados (sólido 36 %, micropapilar 8 %), para las métricas globales se toma de cada patrón un número de sintéticos proporcional a su frecuencia real (2 792 en total).

- **FID y KID** [23, 24], global y por patrón, junto a su **suelo real-vs-real**: la misma distancia entre un subconjunto de reales y el resto. El FID está sesgado al alza con pocas muestras, así que una cifra sin su N y su suelo no dice nada.
- **Distancia de Fréchet con Phikon-v2** [18], porque Inception está entrenado en ImageNet y es poco sensible a la morfología H&E.
- **Precision y recall de manifold** [25] con k = 5 y el mismo número de reales que de sintéticos. Como estas dos métricas dependen de N y no valen 1 ni siquiera entre muestras de la misma distribución [27], las acompañamos de dos referencias: dos mitades de reales (repartidas al azar o sin compartir ROI) y las reconstrucciones del VAE frente a otros reales.
- **DCR relativo**: mediana de la distancia de cada sintético a su real más cercano, dividida por la misma mediana para reales reservados, más un análisis parche a parche con las ocho simetrías (sección 5.6).
- **Utilidad diagnóstica**: un ResNet-18 entrenado con reales, con y sin sintéticos, sobre un test real separado **por ROI**; y la coherencia de etiqueta de los sintéticos, medida con ese ResNet y con una sonda lineal sobre Phikon-v2.
- **Profiling**: imágenes por segundo, VRAM y desglose del tiempo al entrenar y al muestrear.
- **Ranking agregado**: media de rangos de FID, precision, recall y |DCR − 1|.

## 5. Resultados

### 5.1 El decoder del VAE: FID y PSNR no coinciden

Antes de entrenar nada medimos cuánto se pierde solo por codificar y decodificar 2 000 parches reales (tabla 1). El decoder afinado en patología reconstruye peor píxel a píxel (1,2 dB menos de PSNR) pero sus reconstrucciones se parecen más a los reales como distribución (FID 16,6 frente a 21,4). Elegimos el de menor KID. Las dos últimas columnas comparan las reconstrucciones con otros 2 000 reales distintos de sus originales: el autoencoder por sí solo ya baja el recall de 0,86 a 0,76, y el decoder original conserva más recall (0,81) pero a costa de la precision (0,61). Parte del recall que nos falta se pierde, por tanto, antes de generar nada.

| decoder | PSNR (dB) | FID recon. | KID recon. | precision | recall |
|---|---|---|---|---|---|
| `sd-vae-ft-mse` (original) | 24,59 | 21,41 | 0,0170 | 0,615 | 0,806 |
| `sd-vae-ft-ema-path` (patología, usado) | 23,40 | 16,65 | 0,0110 | 0,752 | 0,757 |
| mezcla de pesos, 90 % patología | 23,94 | – | – | 0,756 | 0,781 |
| los propios originales | – | – | – | 0,835 | 0,862 |

Tabla 1. Reconstrucción de 2 000 parches reales con cada decoder (mismo encoder). FID y KID frente a sus originales; precision y recall frente a otros 2 000 reales (media de cinco submuestras; entre dos repartos distintos de los parches estas cifras cambian unos 0,03). La mezcla interpola los pesos de los dos decoders, que son afinados del mismo modelo.

### 5.2 Piloto a igual tiempo de GPU

Cada configuración se entrena 12 minutos en la T4 y se evalúa con 279 sintéticos (tabla 2; con tan pocas muestras el suelo de FID es 36,9 y los recalls no son informativos, así que solo importa el orden). Con flow matching se llega antes que con DDPM en las dos arquitecturas, y con la UNet antes que con el DiT en los dos objetivos, aunque el DiT da un 40 % más de pasos en el mismo tiempo. Es una sola semilla y un plazo corto: dice qué converge antes, no qué acaba mejor. Dos configuraciones adicionales comprueban variantes del DiT: quitar el dropout de etiqueta que `DiTTransformer2DModel` aplica por su cuenta en cada bloque no cambia nada a este plazo, y REPA sale peor porque hace un 30 % menos de pasos por minuto y su ventaja aparece más tarde (sección 5.4).

| configuración | pasos | FID | precision | recall | DCR | rango |
|---|---|---|---|---|---|---|
| **UNet + FM** | 1 772 | **141,6** | **0,57** | 0,05 | **1,10** | **1,25** |
| DiT + FM | 2 493 | 209,8 | 0,32 | 0,01 | 1,20 | 2,50 |
| UNet + DDPM | 1 772 | 198,2 | 0,20 | 0,09 | 1,26 | 2,75 |
| DiT + DDPM | 2 498 | 244,7 | 0,16 | 0,00 | 1,31 | 5,50 |
| DiT + FM sin dropout por bloque | 2 492 | 211,6 | 0,30 | 0,01 | 1,21 | 3,50 |
| DiT + FM + REPA | 1 764 | 261,4 | 0,17 | 0,00 | 1,29 | 5,50 |

Tabla 2. Piloto de 12 minutos por configuración. El rango es la media de rangos sobre las seis; el modelo final se elige entre las cuatro primeras.

### 5.3 Modelo final y puntos de muestreo

Entrenamos 390 minutos la UNet con flow matching (54 742 pasos, unas 61 épocas sobre los latentes aumentados) y, con el mismo tiempo, el DiT con REPA. La tabla 3 da las métricas del enunciado con 2 792 sintéticos.

| modelo y guía | FID | KID | precision | recall | DCR | FD Phikon-v2 | etiqueta |
|---|---|---|---|---|---|---|---|
| UNet, guía clásica 3,0 en t ≤ 0,75 | 17,24 | 0,0116 | **0,813** | 0,585 | 1,020 | 18,45 | 0,97 |
| **UNet, autoguidance 1,25 (galería entregada; 2 repeticiones)** | **15,57** | **0,0108** | 0,795 | 0,640 | 1,023 | 16,37 | 0,89 |
| UNet, autoguidance 1,5 | 19,21 | 0,0146 | 0,735 | 0,655 | 1,033 | **15,74** | – |
| UNet, autoguidance 1,25 + ruido en la etiqueta (3 repeticiones) | 18,47 | 0,0136 | 0,780 | **0,664** | 1,038 | 18,05 | 0,85 |
| UNet, sin guía | 18,62 | 0,0143 | 0,813 | 0,555 | 1,021 | 18,77 | – |
| DiT + REPA, guía 1,5 | 21,24 | 0,0166 | 0,813 | 0,544 | 1,019 | 19,96 | – |
| *reales frente a reales, parches al azar* | 6,73 | 0,0000 | 0,845 | 0,840 | 1 | 1,27 | *0,89* |
| *reales frente a reales, sin compartir ROI* | – | – | 0,780 | 0,795 | – | – | – |
| *reconstrucciones del VAE frente a reales (N = 2 000)* | – | – | 0,752 | 0,757 | – | – | – |
| objetivo del enunciado | < 25 | – | > 0,75 | > 0,65 | ≈ 1 | – | – |

Tabla 3. Métricas globales (2 792 sintéticos frente a 7 135 reales, 50 pasos de Euler; 2 790 en las filas de autoguidance). La fila de autoguidance 1,25 es la media de dos repeticiones (T4 y Mac; recall 0,639 y 0,640) y la de ruido en la etiqueta, de tres (una en la T4 y dos en un Mac, con semillas distintas; recall 0,684, 0,647 y 0,662). «Etiqueta» es la fracción de sintéticos (200–500 por patrón) que una sonda lineal sobre Phikon-v2, entrenada solo con reales, asigna al patrón pedido (media de 10 particiones por ROI); en la fila de reales es su acierto en ROIs que no ha visto. Las filas en cursiva son referencias medidas solo con datos reales. El DiT + REPA usa la guía que eligió su propio barrido y se muestreó en un Mac; sus suelos salen idénticos a los de la T4.

**El recall es el objetivo difícil.** Con la guía que eligió el barrido el recall es 0,585. La guía clásica no lo mueve (0,574, 0,581 y 0,585 con escalas 1,5, 2 y 3 en t ≤ 0,75; 0,555 sin guía). Con autoguidance 1,25 sube a 0,64 y además mejoran el FID y la distancia con Phikon; con 1,5 llega a 0,655 pero la precision cae a 0,735, es decir, entre 1,25 y 1,5 se cambia precision por recall casi uno a uno. Añadir a autoguidance 1,25 ruido en el embedding de clase durante el primer tramo del muestreo (CADS [28], ruido de escala 0,15 que se apaga entre t = 0,9 y t = 0,5) sube el recall sin perder precision: 0,684 en la T4 y 0,647 y 0,662 al repetirlo en un Mac con otras semillas, es decir, 0,66 ± 0,02 con precision 0,78 y FID 18,4. Queda justo en el objetivo de 0,65 y una de las tres repeticiones no lo alcanza, así que no lo damos por cumplido. El mismo ruido con la guía clásica no sirve (recall 0,581).

**Qué punto entregar: fidelidad a la etiqueta y utilidad.** Una sonda lineal sobre Phikon-v2, entrenada con reales en 10 particiones por ROI, acierta el patrón en el 89,2 ± 2,8 % de los reales que no ha visto (94,6 % si solo se pide acertar el grado). En los sintéticos de la guía clásica acierta el 97,3 % (grado 98,5 %): son más típicos que los reales, y eso explica que cubran menos. En los de autoguidance acierta el 88,7 % (grado 93,3 %), lo mismo que en reales y con la misma confusión (acinar tomado por papilar: 11 % frente a 12 %); con el ruido añadido baja al 84,9 % (90,2 %), ya por debajo de los reales, y el FID de lepídico y sólido empeora (45 y 35). La variedad que gana autoguidance no son casos frontera: con 200 sintéticos por patrón cubre en el espacio de Phikon el 20 % de los reales frente al 7 % de la guía clásica, por igual entre los reales que la sonda clasifica con más y con menos confianza. Y sirve: añadidos al entrenamiento de la sonda, 200 sintéticos por patrón suben el F1 macro en test real 1,0 puntos con la guía clásica y 1,9 con autoguidance (diferencia +0,9 ± 0,7, a favor en 9 de 10 particiones). Por eso la galería entregada es la de autoguidance 1,25, que además tiene el mejor FID global y por patrón.

**Cómo leer ese recall.** Las referencias de la tabla 3 dicen tres cosas. Primero, la precision ya está donde están los reales entre sí (0,78–0,85), así que ahí no queda margen. Segundo, el recall tiene un techo bastante por debajo de 1: dos mitades de reales que no comparten ROI dan 0,80, y las reconstrucciones del VAE, 0,76. El objetivo de 0,65 sigue por debajo de ese techo, pero una parte de lo que falta es del autoencoder y no del generador. Tercero, el recall del generador cae al aumentar el número de muestras (0,71 con los 558 parches de la galería, 0,585 con 2 792) mucho más que el de los reales (0,84 y 0,78): al generar más, los sintéticos repiten zonas en vez de cubrir zonas nuevas. Por eso recalls medidos con N distinto no se pueden comparar. En el espacio de Phikon-v2 la distancia a los reales es mayor que en el de Inception: distancia de Fréchet 18,5 frente a un suelo de 1,3.

| patrón | reales | FID | FID autog. | suelo (N) | recall sint. / real | etiqueta ResNet / Phikon |
|---|---|---|---|---|---|---|
| lepídico | 1 176 | 33,2 | 27,2 | 27,8 (588) | 0,69 / 0,83 | 1,00 / 1,00 |
| acinar | 1 638 | 33,5 | 27,5 | 24,0 (819) | 0,60 / 0,81 | 0,97 / 0,88 |
| papilar | 1 202 | 30,3 | 26,5 | 28,3 (601) | 0,62 / 0,86 | 0,88 / 0,96 |
| micropapilar | 564 | 44,1 | 36,6 | 39,2 (282) | 0,67 / 0,70 | 0,97 / 0,99 |
| sólido | 2 555 | 25,6 | 24,7 | 14,0 (1 000) | 0,69 / 0,86 | 0,98 / 1,00 |

Tabla 4. Métricas por patrón con la guía clásica 3,0. FID con 1 000 sintéticos («FID autog.» es el mismo FID con autoguidance 1,25); su suelo es el FID entre dos partes de los reales del patrón, con el tamaño indicado. Recall con 200 sintéticos y 200 reales, junto al recall entre dos grupos de 200 reales que no comparten ROI. Las dos últimas cifras son la fracción de 200 sintéticos que cada clasificador, entrenado solo con reales, asigna al patrón pedido.

Por patrón (tabla 4 y figura 1) hay que tener cuidado con los suelos de FID: salvo en el sólido, se calculan con la mitad de los reales del patrón, y con tan pocas muestras salen altos. Repitiendo el cálculo con reales de sólido submuestreados a esos tamaños, el suelo con el N de la comparación sería de unos 16–22 y no de 24–39, así que todos los patrones quedan a una distancia de su suelo parecida a la del sólido (unos 12 puntos). Con autoguidance el FID baja en los cinco patrones (25–37). La falta de recall se concentra en el papilar y el acinar, que son los patrones con más ROIs distintas; el micropapilar está ya en lo que dan sus propios reales. No es un problema de tinción: el color medio coincide con el de los reales (1 a 5 niveles por canal) y las ROIs peor cubiertas no son las de color más raro ni las más pequeñas (|r| < 0,15). Lo que falta es variedad de estructura.

<img src="figures/fig_real_vs_sintetico.png" width="380">

Figura 1. Parches reales (izquierda) y sintéticos de la UNet (derecha), elegidos al azar, sin seleccionar.

### 5.4 UNet frente a DiT, y qué aporta REPA

<img src="figures/fig_curvas_kid.png" width="360">

Figura 2. KID de seguimiento (200 sintéticos cada 3 000 pasos) y pérdida de entrenamiento de las tres ejecuciones largas.

La UNet llega a un KID de seguimiento de 0,042 en 9 000 pasos (unos 63 minutos de T4); el DiT con REPA necesita 36 000 (unos 259 minutos). Con 7 000 parches probablemente pesa más el sesgo convolucional de la UNet que la capacidad del DiT para escalar con muchos datos [11, 15].

Para saber si REPA ayuda entrenamos un control: el mismo DiT sin alineación, con la misma configuración (en un Mac, mucho más lento, por lo que la curva llega a 30 000 pasos). Por paso, REPA empieza peor, empata a los 12 000 pasos y después va por delante (KID 0,043 frente a 0,051 a los 30 000). Por minuto de GPU, en cambio, cuesta un 30 % de velocidad (157 frente a 222 img/s) y un 36 % más de VRAM (8,5 frente a 6,3 GB), porque la pérdida de alineación se calcula sobre 256 tokens de dimensión 1 024 por imagen. Las dos cosas se compensan hasta donde llega el control: REPA con Phikon-v2 no acelera el entrenamiento en tiempo real. Es una sola semilla y un KID con 200 muestras, así que lo damos como indicio; el artículo original [17] mide en pasos y con ImageNet.

### 5.5 Elección de la guía y del solver

La guía clásica (escala 3 en t ≤ 0,75) la eligió el ranking agregado en un barrido de 13 configuraciones con 279 sintéticos cada una. Esa elección estaba dentro del ruido: a ese tamaño la misma configuración cambia 1 punto de FID entre dos ejecuciones y autoguidance salía descartada, mientras que con 2 792 sintéticos (tabla 3) autoguidance 1,25 es mejor en FID, recall y distancia con Phikon. Un barrido con pocas muestras sirve para descartar lo que va claramente mal (autoguidance con escala 2 o más sube el FID a 67–82), no para elegir entre configuraciones parecidas.

Con el solver pasa algo parecido (279 sintéticos): Heun con 10 pasos (FID 46,1) es indistinguible de Euler con 50 (47,7) y de Heun con 25 (47,5), usa el 38 % de las evaluaciones de red y genera un 45 % más rápido. Euler con 10 pasos sí es claramente peor (66,1).

### 5.6 Utilidad diagnóstica y memorización

Las pruebas de este apartado con ResNet-18 se hicieron con los sintéticos de la guía clásica. **Coherencia de etiqueta.** Un ResNet-18 entrenado solo con reales asigna el patrón pedido al 94,6 % de esos sintéticos (tres particiones), más que su exactitud en reales de test (82,3 %): otra señal de que son más típicos que los reales (apartado 5.3).

**Aumento de datos.** Separando train y test por ROI, añadir 1 000 sintéticos al entrenamiento sube la exactitud en test real de 0,823 a 0,853 y el F1 macro de 0,811 a 0,845. La mejora aparece en las tres particiones (+3,2, +4,1 y +1,7 puntos) y es una cota optimista, porque el generador ha visto las ROIs de test.

**Micropapilar escaso: depende del clasificador.** Simulamos el caso que motiva el trabajo dejando solo el 10 % del micropapilar real (41 parches) y añadiendo 50, 200 u 800 sintéticos de ese patrón. No encontramos ningún beneficio: el F1 macro baja de 0,799 a 0,761, 0,753 y 0,745, y el recall de micropapilar no mejora de forma clara (0,65 sin sintéticos; 0,65, 0,53 y 0,66 con ellos, con mucha variación entre particiones). Coincide con un trabajo reciente que tampoco encuentra ganancia [8]. Con la sonda sobre Phikon-v2 y 10 particiones, en cambio, 200 sintéticos de micropapilar suben su recall de 0,63 a 0,68 (+5 ± 5 puntos, en 9 de 10 particiones), igual con las dos guías. Las dos pruebas son favorables al generador, que vio todo el micropapilar real: el beneficio existe con un clasificador de rasgos preentrenados, es pequeño y no aparece al entrenar una red desde cero.

**Memorización.** El DCR global es 1,02: los sintéticos están tan lejos de su real más cercano como los reales reservados. Parche a parche, comparando cada sintético (guía clásica) en sus ocho simetrías con los reales de su patrón, no hay copias (la distancia mínima es 7,4–8,2, lejos de cero), aunque entre el 2,5 % y el 5,5 % de los sintéticos quedan más cerca de un real que el 1 % más cercano de los pares de reales de ROIs distintas. Es lo esperable tras 61 épocas sobre 7 000 imágenes [26].

### 5.7 Profiling en la T4

| | UNet + FM | DiT + FM | DiT + FM + REPA |
|---|---|---|---|
| parámetros (M) | 42,9 | 35,2 | 35,2 (+ proyector) |
| entrenamiento (img/s, FP16, lote 64) | 158 | 222 | 155 |
| memoria pico al entrenar (GB) | 7,2 | 6,3 | 8,5 |
| minutos de T4 hasta KID 0,042 | 63 | – | 259 |
| muestreo con 10 / 25 / 50 pasos de Euler (img/s) | 4,7 / 3,7 / 2,8 | – | 4,7 / 3,9 / 2,9 |

Tabla 5. Rendimiento en una Tesla T4 de Kaggle. Las img/s de entrenamiento son la mediana de las medidas cada 100 pasos; contando las pausas de evaluación la media de la UNet baja a 150. La memoria es la asignada por PyTorch (`max_memory_allocated`), no la reservada. La columna del DiT sin REPA sale del piloto de 12 minutos.

Codificar los latentes una sola vez es la decisión que más acelera: el entrenamiento no pasa por el VAE y una época de 57 080 latentes dura unos 6 minutos. En el muestreo, ajustando el tiempo por imagen frente al número de evaluaciones de red de la ablación de solvers, sale un coste fijo de unos 0,18 s por imagen (decodificar con el VAE en FP32; guardar el PNG no se cronometra) más 1,8 ms por evaluación de red: con Euler de 50 pasos la mitad del tiempo ya no es de la red, y con Heun de 10 pasos es el 73 %. Por eso reducir pasos solo sube de 2,8 a 4,7 img/s. Para comprobarlo medimos el modelo aparte en la T4 (`tools/profiling_t4.py`, tabla 6). Un paso de entrenamiento dura 380 ms, de los que 131 son la pasada hacia delante, 218 la retropropagación, 20 el optimizador y 11 la EMA, con la GPU al 97–99 % y 67 W (unos 0,44 kWh por entrenamiento). FP16 casi duplica la velocidad de FP32, `channels_last` la empeora un 14 % y subir el lote de 64 a 256 solo da un 8 % más a cambio de triplicar la memoria. En el muestreo, decodificar en FP16 es 2,5 veces más rápido que en FP32, sin valores no numéricos y con el 95 % de los píxeles idénticos, y el muestreo completo pasa de 2,5 a 3,5 img/s; queda como opción (`DECODE_FP16`, desactivada por defecto: este informe usa FP32).

| entrenamiento (lote 64 salvo indicación) | img/s | memoria (GB) | | muestreo de 64 imágenes, Euler 50 | segundos |
|---|---|---|---|---|---|
| FP16 (configuración usada) | 168 | 3,5 | | red (100 evaluaciones) | 13,6 |
| FP32 | 91 | 4,3 | | decoder en FP32 (usado) | 12,0 |
| FP16 + `channels_last` | 144 | 3,5 | | decoder en FP16 | 4,8 |
| FP16, lote 32 / 128 / 256 | 148 / 175 / 182 | 2,2 / 6,3 / 11,8 | | guardar los PNG | 1,0 |

Tabla 6. Micro-benchmark de la UNet en una T4 con datos aleatorios (30 pasos tras 10 de calentamiento). La memoria es la asignada por PyTorch solo para el modelo; en el entrenamiento real el proceso tiene además el VAE y Phikon-v2 cargados.

La acumulación de gradiente está implementada pero no hizo falta. Todo el trabajo ha consumido unas 30 horas de T4.

## 6. Discusión y limitaciones

- **Recall.** El punto entregado se queda en 0,64, a 0,01 del objetivo; el que lo supera (0,66 ± 0,02) baja la fidelidad a la etiqueta por debajo de la de los reales. El generador cubre menos variedad que los reales (0,80). Probaríamos un autoencoder con menos pérdida y parches con más contexto (512 px reducidos a 256).
- **Campo de visión.** Un parche de 256 px a 0,45 µm/px cubre unos 115 µm. Lepídico, acinar y papilar se definen por arquitectura que a menudo no cabe en ese campo, así que la etiqueta de la máscara no garantiza que el parche muestre el rasgo que define el patrón.
- **Se evalúa contra los datos de entrenamiento** y el punto de muestreo se elige con las mismas métricas que se informan. La separación de las referencias es por ROI, no por paciente: los nombres de archivo no permiten agrupar por paciente.
- **El generador ha visto los ROIs de test del clasificador.** La mejora de +3 puntos es una cota optimista; hacerlo bien exige entrenar un generador por partición, que no cabe en el presupuesto.
- **Una sola semilla y muestras pequeñas** en el piloto, el barrido de guía, el solver y el control sin REPA. Solo las tablas 3 y 4 usan el conjunto grande.
- **Sin validación de un patólogo.** La coherencia de etiqueta la miden clasificadores; un 95 % no garantiza que la morfología sea correcta a ojos de un experto.

## 7. Conclusiones

Con 7 135 parches y una T4 se puede entrenar desde cero un generador condicional de patrones de LUAD con FID global de 15,6, precision 0,80, recall 0,64 y sin memorización apreciable. El recall depende de cómo se muestrea: la guía clásica da 0,59 porque genera parches más típicos que los reales, y autoguidance da 0,64 con parches tan reconocibles como los reales y el doble de útiles para un clasificador. De lo que hemos medido destacamos tres cosas. La primera es de método: precision y recall hay que leerlos contra lo que dan los propios datos reales con el mismo N (0,78–0,85 entre reales, 0,76 de recall tras pasar por el VAE), no contra 1, y un barrido con pocas muestras no sirve para elegir el punto de muestreo. La segunda es que alinear el DiT con un encoder de patología mejora la calidad por paso pero, con el presupuesto medido en horas, no compensó su coste. La tercera es sobre la utilidad: los sintéticos mejoran un clasificador como aumento general, pero ante la falta de micropapilar real, que era la motivación clínica, el beneficio es pequeño y depende del clasificador.

## 8. Reproducibilidad

El repositorio contiene un único notebook (`LUAD_generative_patches.ipynb`, generado por `tools/make_notebook.py`) que hace todo el recorrido: extracción de parches, latentes, piloto, entrenamiento, evaluación, galería y ablaciones. Todo se configura en el diccionario `CFG` de la primera celda, con semillas fijas; cada variante de este informe es una línea de `--set CLAVE=VALOR` documentada en el README. Una prueba de humo (`SMOKE_TEST`) recorre el pipeline entero en CPU en unos minutos. Las cifras de este informe están en los JSON de `results/`, y los checkpoints y la galería, enlazados en el README.

## Referencias

1. Moreira AL et al. A grading system for invasive pulmonary adenocarcinoma: a proposal from the International Association for the Study of Lung Cancer Pathology Committee. *J Thorac Oncol* 2020;15(10):1599–1610.
2. Bossé Y et al. A simplified version of the IASLC grading system for invasive pulmonary adenocarcinomas with improved prognosis discrimination. *Am J Surg Pathol* 2023;47(6):686–693.
3. Thunnissen E et al. Reproducibility of histopathological subtypes and invasion in pulmonary adenocarcinoma. An international interobserver study. *Mod Pathol* 2012;25(12):1574–1583.
4. Warth A et al. Interobserver variability in the application of the novel IASLC/ATS/ERS classification for pulmonary adenocarcinomas. *Eur Respir J* 2012;40(5):1221–1227.
5. Yellapragada S et al. PathLDM: text conditioned latent diffusion model for histopathology. WACV 2024:5170–5179.
6. Yellapragada S et al. PixCell: a generative foundation model for digital histopathology images. arXiv:2506.05127, 2025.
7. Duboudin T et al. CytoSyn: a foundation diffusion model for histopathology. Tech report. arXiv:2603.18089, 2026.
8. Sprockel Díaz JJ et al. Synthetic histopathological image generation for lung adenocarcinoma subtypes: an exploratory diffusion model study. *J Med Artif Intell* 2026;9:63.
9. Pan X et al. The artificial intelligence-based model ANORAK improves histopathological grading of lung adenocarcinoma. *Nat Cancer* 2024;5(2):347–363. Datos: Zenodo 10016027.
10. Yellapragada S et al. Pathology image compression with pre-trained autoencoders. arXiv:2503.11591, 2025. Decoder: `StonyBrook-CVLab/sd-vae-ft-ema-path`.
11. Peebles W, Xie S. Scalable diffusion models with transformers. ICCV 2023.
12. Ho J, Salimans T. Classifier-free diffusion guidance. arXiv:2207.12598, 2022.
13. Lipman Y et al. Flow matching for generative modeling. ICLR 2023.
14. Liu X et al. Flow straight and fast: learning to generate and transfer data with rectified flow. ICLR 2023.
15. Esser P et al. Scaling rectified flow transformers for high-resolution image synthesis. ICML 2024.
16. Ho J et al. Denoising diffusion probabilistic models. NeurIPS 2020.
17. Yu S et al. Representation alignment for generation: training diffusion transformers is easier than you think. ICLR 2025.
18. Filiot A et al. Phikon-v2, a large and public feature extractor for biomarker prediction. arXiv:2409.09173, 2024.
19. Singh J et al. What matters for representation alignment: global information or spatial structure? arXiv:2512.10794, 2025.
20. Kynkäänniemi T et al. Applying guidance in a limited interval improves sample and distribution quality in diffusion models. NeurIPS 2024.
21. Karras T et al. Guiding a diffusion model with a bad version of itself. NeurIPS 2024.
22. Parmar G et al. On aliased resizing and surprising subtleties in GAN evaluation. CVPR 2022.
23. Heusel M et al. GANs trained by a two time-scale update rule converge to a local Nash equilibrium. NeurIPS 2017.
24. Bińkowski M et al. Demystifying MMD GANs. ICLR 2018.
25. Kynkäänniemi T et al. Improved precision and recall metric for assessing generative models. NeurIPS 2019.
26. Bonnaire T et al. Why diffusion models don't memorize: the role of implicit dynamical regularization in training. NeurIPS 2025 (arXiv:2505.17638).
27. Naeem MF et al. Reliable fidelity and diversity metrics for generative models. ICML 2020 (arXiv:2002.09797).
28. Sadat S et al. CADS: unleashing the diversity of diffusion models through condition-annealed sampling. ICLR 2024 (arXiv:2310.17347).
