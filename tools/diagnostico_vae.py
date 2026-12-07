"""Cuanta precision y recall se pierden solo por pasar por el autoencoder, y que pasa al mezclar los dos decoders.

Codifica N parches reales con el VAE, los decodifica con una mezcla de pesos de los dos decoders,
(1 - a) * original + a * patologia, y compara esas reconstrucciones con OTROS N reales (no sus originales) con la
misma precision/recall que el notebook (prdc, k = 5, rasgos Inception de clean-fid). a = 0 es el decoder original
y a = 1 el de patologia. Como referencia se comparan tambien los propios originales con esos otros reales.

Uso: python tools/diagnostico_vae.py <carpeta_reales_por_patron> <salida.json> [N] [carpeta_temporal]
"""
import copy, glob, json, os, sys, tempfile
from pathlib import Path

import numpy as np
import torch
from cleanfid import fid as cfid
from diffusers import AutoencoderKL
from PIL import Image
from prdc import compute_prdc

BASE, ALT = "stabilityai/sd-vae-ft-mse", "StonyBrook-CVLab/sd-vae-ft-ema-path"
ALPHAS, SEED = (0.0, 0.5, 0.75, 0.9, 1.0), 1234
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load(files):
    x = np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) for f in files])
    return torch.from_numpy(x).permute(0, 3, 1, 2) / 127.5 - 1


def main():
    real_dir, out_path = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    tmp = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(tempfile.mkdtemp())
    files = sorted(glob.glob(os.path.join(real_dir, "*", "*.png")))
    perm = np.random.default_rng(SEED).permutation(len(files))
    rec_files = [files[i] for i in perm[:n]]; other = [files[i] for i in perm[n:]]       # disjuntos
    inc = cfid.build_feature_extractor("clean", torch.device("cpu"), use_dataparallel=False)
    def feats(fs, desc):
        return np.asarray(cfid.get_files_features(fs, inc, num_workers=0, batch_size=64, device=torch.device("cpu"),
                                                  mode="clean", description=desc), dtype=np.float64)
    f_other, f_orig = feats(other, "otros reales"), feats(rec_files, "originales")
    def pr(f):
        rows = []
        for rep in range(5):
            b = np.random.default_rng(SEED + rep).choice(len(f_other), n, replace=False)
            r = compute_prdc(real_features=f_other[b], fake_features=f, nearest_k=5)
            rows.append([r["precision"], r["recall"], r["density"], r["coverage"]])
        return dict(zip(("precision", "recall", "density", "coverage"), np.mean(rows, 0).round(4).tolist()))
    res = {"n": n, "decoder_original": BASE, "decoder_patologia": ALT, "originales": pr(f_orig), "mezcla": {}}
    print("originales", res["originales"], flush=True)
    base = AutoencoderKL.from_pretrained(BASE).to(DEV).eval(); alt = AutoencoderKL.from_pretrained(ALT).to(DEV).eval()
    with torch.no_grad():
        lat = torch.cat([base.encode(load(rec_files[i:i + 16]).to(DEV)).latent_dist.mean.cpu() for i in range(0, n, 16)])
    sb, sa = base.state_dict(), alt.state_dict()
    for a in ALPHAS:
        mix = copy.deepcopy(base)
        mix.load_state_dict({k: ((1 - a) * sb[k] + a * sa[k]) if k.startswith(("decoder.", "post_quant_conv.")) and sb[k].is_floating_point() else sb[k] for k in sb})
        d = tmp / f"mezcla_{a}"; d.mkdir(parents=True, exist_ok=True); psnr, out = [], []
        with torch.no_grad():
            for i in range(0, n, 8):
                x0 = load(rec_files[i:i + 8]); x = mix.decode(lat[i:i + 8].to(DEV)).sample.clamp(-1, 1).cpu()
                psnr += (10 * torch.log10(4 / ((x - x0) ** 2).mean((1, 2, 3)))).tolist()
                for j, im in enumerate(((x.permute(0, 2, 3, 1) + 1) * 127.5).round().byte().numpy()):
                    out.append(str(d / f"{i + j:05d}.png")); Image.fromarray(im).save(out[-1])
        res["mezcla"][str(a)] = {"psnr": float(np.mean(psnr)), **pr(feats(out, f"mezcla {a}"))}
        print(a, res["mezcla"][str(a)], flush=True); del mix
    Path(out_path).write_text(json.dumps(res, indent=2)); print("escrito", out_path)


if __name__ == "__main__":
    main()
