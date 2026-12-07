"""Comprueba que decodificar el VAE en FP16 da las mismas imagenes que en FP32: decodifica los mismos latentes
reales de las dos formas y compara los PNG resultantes (niveles de gris, 0-255).

Uso: python tools/validar_fp16.py <latentes.pt> <salida.json> [N]
"""
import json, sys

import numpy as np
import torch
from diffusers import AutoencoderKL

SCALE, SEED = 0.18215, 1234
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def main():
    lat_path, out_path = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    lat = torch.load(lat_path, map_location="cpu")["latents"].float()
    lat = lat[np.random.default_rng(SEED).choice(lat.shape[0], n, replace=False)]
    vae = AutoencoderKL.from_pretrained("StonyBrook-CVLab/sd-vae-ft-ema-path").to(DEV).eval()
    def decode(half):
        m = vae.half() if half else vae.float(); out = []
        for i in range(0, n, 8):
            z = (lat[i:i + 8] / SCALE).to(DEV); z = z.half() if half else z
            x = m.decode(z).sample.float().clamp(-1, 1)
            out.append(((x + 1) * 127.5).round().cpu())
        return torch.cat(out)
    a = decode(False); b = decode(True); d = (a - b).abs()
    res = {"dispositivo": str(DEV), "n": n, "no_numericos_fp16": bool(torch.isnan(b).any()),
           "diferencia_media_niveles": float(d.mean()), "diferencia_maxima_niveles": float(d.max()),
           "fraccion_pixeles_distintos": float((d > 0).float().mean()), "fraccion_pixeles_mas_de_1_nivel": float((d > 1).float().mean()),
           "fraccion_pixeles_mas_de_2_niveles": float((d > 2).float().mean()),
           "psnr_fp16_vs_fp32_dB": float(10 * torch.log10(255 ** 2 / ((a - b) ** 2).mean()))}
    open(out_path, "w").write(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
