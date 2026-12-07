"""Convierte docs/informe_final.md a PDF (A4) con markdown + xhtml2pdf.
Uso: python tools/build_pdf.py [docs/informe_final.md] [docs/informe_final.pdf]
"""
import sys, re
from pathlib import Path
import markdown
import matplotlib
from xhtml2pdf import pisa

# Helvetica (la fuente por defecto del PDF) no tiene simbolos como ≈, ≤ o ε: se incrusta DejaVu Sans,
# que viene con matplotlib, para no depender de las fuentes del sistema.
TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/informe_final.md").resolve()
out = Path(sys.argv[2] if len(sys.argv) > 2 else src.with_suffix(".pdf"))
md = src.read_text(encoding="utf-8")
if re.search(r"\{\{[A-Z_0-9]+\}\}", md):
    sys.exit("El informe tiene marcadores {{...}} sin rellenar: " + ", ".join(sorted(set(re.findall(r"\{\{[A-Z_0-9]+\}\}", md)))))
html = markdown.markdown(md, extensions=["tables", "sane_lists"])
# titulo y autor: primera linea h1 + parrafo
css = f"""
@font-face {{ font-family: DejaVu; src: url("{TTF / 'DejaVuSans.ttf'}"); }}
@font-face {{ font-family: DejaVu; src: url("{TTF / 'DejaVuSans-Bold.ttf'}"); font-weight: bold; }}
@font-face {{ font-family: DejaVu; src: url("{TTF / 'DejaVuSans-Oblique.ttf'}"); font-style: italic; }}
@font-face {{ font-family: DejaVuMono; src: url("{TTF / 'DejaVuSansMono.ttf'}"); }}
""" + """
@page { size: A4; margin: 1.8cm 1.9cm 1.8cm 1.9cm; @frame footer { -pdf-frame-content: footer; bottom: 0.8cm; height: 0.6cm; } }
body { font-family: DejaVu; font-size: 8.2pt; line-height: 1.21; text-align: justify; }
h1 { font-size: 14pt; text-align: center; margin: 0 0 4pt 0; line-height: 1.2; }
h2 { font-size: 10.8pt; margin: 10pt 0 3pt 0; border-bottom: 0.5pt solid #777; }
h3 { font-size: 9.4pt; margin: 7pt 0 2pt 0; }
p { margin: 0 0 3pt 0; }
table { width: 100%; margin: 3pt 0 4pt 0; font-size: 7.2pt; }
th, td { border: 0.5pt solid #999; padding: 1.5pt 3pt; }
th { background: #eeeeee; }
img { max-width: 100%; }
p.fig { text-align: center; }
ol { margin: 0 0 0 14pt; font-size: 6.8pt; } ul { margin: 0 0 4pt 14pt; } li { margin: 0 0 1.5pt 0; }
code { font-family: DejaVuMono; font-size: 7.6pt; }
blockquote { color: #555; font-size: 8.5pt; }
"""
doc = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{html}<div id='footer' style='text-align:center;font-size:8pt;color:#666'>Página <pdf:pagenumber> de <pdf:pagecount></div></body></html>"
def link_cb(uri, rel):
    p = (src.parent / uri).resolve()
    return str(p) if p.exists() else uri
with open(out, "wb") as f:
    status = pisa.CreatePDF(doc, dest=f, link_callback=link_cb, encoding="utf-8")
from pypdf import PdfReader
print("escrito", out, "| errores:", status.err, "| paginas:", len(PdfReader(str(out)).pages))
