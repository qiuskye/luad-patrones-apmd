# Análisis del dataset ANORAK (trainset.zip, Zenodo 10016027)

Análisis realizado el 23/10/2026 sobre el fichero original (1 787 729 771 bytes, MD5
`f0891e361b18aba06723a46405352ab8`, coincide con Zenodo).

## Estructura

```
trainset/
├── image/   731 ROIs (589 .png + 142 .jpg), RGB, tamaño variable
└── mask/    731 .mat, variable `mask`, uint8 H×W, valores 0..6
```

Emparejamiento 1:1 por nombre base (`train001_Da382.png` ↔ `train001_Da382.mat`), sin
desajustes de tamaño entre imagen y máscara. Resolución nativa ≈ 0,45 µm/px (TRACERx, ×20);
el enunciado habla de 0,50 µm/px, diferencia del 10 % que se ha decidido no corregir.

| Tamaño de ROI (H×W) | mín | mediana | máx |
|---|---|---|---|
| píxeles | 190×132 | 1185×1293 | 2000×2000 |

7 ROIs tienen algún lado menor de 256 px; 354 ROIs tienen ambos lados ≥ 1024 px.

## Etiquetas (esquema oficial de ANORAK)

| id | patrón | % píxeles | ROIs donde es dominante |
|---|---|---|---|
| 0 | otros (estroma, no tejido, normal) | 66,21 | 94 |
| 1 | cribriforme (excluido) | 3,35 | 69 |
| 2 | micropapilar | 1,24 | 69 |
| 3 | sólido | 11,87 | 107 |
| 4 | papilar | 5,84 | 125 |
| 5 | acinar | 6,25 | 181 |
| 6 | lepídico | 5,24 | 86 |

## Por qué la pureza se mide sobre los píxeles de tumor

Los patrones glandulares (acinar, lepídico, papilar) llevan estroma intercalado etiquetado como
`0`. Exigir que el 95 % de **todos** los píxeles del parche sean de un patrón deja casi sin datos a
esas clases; medir la pureza solo sobre los píxeles de tumor y exigir una fracción mínima de tumor
refleja cómo un patólogo asigna el patrón a una región.

| Criterio (256 px, paso 256) | lepídico | acinar | papilar | micropapilar | sólido |
|---|---|---|---|---|---|
| ≥ 95 % de todos los píxeles | 22 | 16 | 72 | 24 | 912 |
| 100 % de todos los píxeles | 3 | 1 | 13 | 13 | 597 |
| **≥ 90 % del tumor, ≥ 30 % tumor** | 1 399 | 1 663 | 1 288 | 185 | 2 569 |
| ≥ 90 % del tumor, ≥ 50 % tumor | 953 | 807 | 1 018 | 112 | 2 183 |

Con paso 128 (solape 50 %) el micropapilar sube a 617 ventanas candidatas. Las ventanas de
512 px reducidas a 256 se descartaron: solo 20 a 49 parches de micropapilar.

## Resultado de la extracción del notebook (criterio final + QC)

Pureza ≥ 90 % del tumor, ≥ 30 % de tumor, cribriforme < 5 %, tejido ≥ 60 %, varianza del
Laplaciano ≥ 15, paso 256 (128 para micropapilar):

| patrón | parches |
|---|---|
| sólido | 2 555 |
| acinar | 1 638 |
| papilar | 1 202 |
| lepídico | 1 176 |
| micropapilar | 564 |
| **total** | **7 135** |

Rechazos: 771 por pureza, 401 por poco tejido, 67 por cribriforme, 0 por desenfoque.

## Otros ficheros entregados por el profesor

- `MetaData_Release_1.0.csv`: metadatos de 143 WSI del dataset DHMC (Dartmouth) con etiqueta de
  patrón predominante por slide (acinar 59, sólido 51, lepídico 19, micropapilar 9, papilar 5) a
  ≈ 0,48 µm/px. No contiene parches ni máscaras; no se usa en este proyecto.
- `fig5b_*_individual_pix.txt`: recuentos de píxeles por patrón para reproducir la figura 5b del
  artículo de ANORAK. No se usan.
- `a_simplified_version_of_the_iaslc_grading_system.5.pdf`: Bossé et al., validación del sistema
  de grados IASLC (corte del 20 % de sólido + micropapilar). Referencia clínica para el informe.
