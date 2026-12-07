"""Figura de parches reales frente a sinteticos, una fila por patron.
Uso: python tools/make_grid.py <carpeta_reales> <carpeta_galeria> <salida.png> [n_por_lado]
Las dos carpetas tienen una subcarpeta por patron. Los parches se eligen al azar con semilla fija.
"""
import random, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

CLASES = [("lepidic", "lepídico"), ("acinar", "acinar"), ("papillary", "papilar"),
          ("micropapillary", "micropapilar"), ("solid", "sólido")]

def main():
    reales, galeria, salida = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    rng = random.Random(0)
    fig, ejes = plt.subplots(len(CLASES), 2 * n, figsize=(2 * n * 0.72, len(CLASES) * 0.74))
    for f, (clase, nombre) in enumerate(CLASES):
        elegidos = [rng.sample(sorted((d / clase).glob("*.png")), n) for d in (reales, galeria)]
        for c, ruta in enumerate(elegidos[0] + elegidos[1]):
            ax = ejes[f, c]
            ax.imshow(Image.open(ruta).convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            for lado in ax.spines.values():
                lado.set_linewidth(0.3)
            if c == 0:
                ax.set_ylabel(nombre, fontsize=6.5)
    ejes[0, n // 2].set_title("reales", fontsize=7.5)
    ejes[0, n + n // 2].set_title("sintéticos", fontsize=7.5)
    fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0.035, right=0.985, top=0.955, bottom=0.003)
    # separacion visual entre el bloque real y el sintetico
    for f in range(len(CLASES)):
        for c in range(n, 2 * n):
            p = ejes[f, c].get_position()
            ejes[f, c].set_position([p.x0 + 0.008, p.y0, p.width, p.height])
    fig.savefig(salida, dpi=260)
    print("escrito", salida)

if __name__ == "__main__":
    main()
