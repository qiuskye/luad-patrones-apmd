"""Micro-benchmark en GPU del modelo entregado (UNet de 42,9 M en latente 4x32x32). No necesita datos: usa
latentes y etiquetas aleatorios, porque solo se mide tiempo y memoria.

Mide: (1) desglose de un paso de entrenamiento (forward, backward, optimizador, EMA); (2) img/s y VRAM segun
precision (FP16/FP32), tamano de lote, channels_last y modo de cuDNN; (3) desglose del muestreo (red, decoder
del VAE en FP32 y FP16, guardado de PNG); (4) potencia y uso de la GPU leidos de nvidia-smi.

Uso: python tools/profiling_t4.py [salida.json]      (unos 6 minutos en una T4)
"""
import io, json, subprocess, sys, threading, time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, UNet2DModel
from diffusers.training_utils import EMAModel
from PIL import Image

DEV = torch.device("cuda")
LAT, NUM_CLASSES, SCALE = 32, 5, 0.18215
UNET = dict(sample_size=LAT, in_channels=4, out_channels=4, layers_per_block=2, block_out_channels=(128, 256, 384),
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"), attention_head_dim=8,
            num_class_embeds=NUM_CLASSES + 1, norm_num_groups=32)
RES = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}


def sync():
    torch.cuda.synchronize()


class Smi:
    """Muestrea nvidia-smi cada 0,5 s mientras dura el bloque."""
    def __enter__(self):
        self.rows, self.stop = [], False
        def loop():
            while not self.stop:
                out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=power.draw,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                try: self.rows.append([float(v) for v in out.strip().split(",")])
                except ValueError: pass
                time.sleep(0.5)
        self.th = threading.Thread(target=loop, daemon=True); self.th.start(); return self
    def __exit__(self, *a):
        self.stop = True; self.th.join()
    def mean(self):
        r = np.array(self.rows) if self.rows else np.zeros((1, 2))
        return {"potencia_W": float(r[:, 0].mean()), "uso_gpu_pct": float(r[:, 1].mean()), "muestras": len(self.rows)}


def train_bench(batch=64, amp=True, channels_last=False, benchmark=False, steps=30, warmup=10, breakdown=False):
    """Mismo paso que el notebook: flow matching, AdamW, recorte de gradiente, EMA."""
    torch.backends.cudnn.benchmark = benchmark; torch.backends.cudnn.deterministic = not benchmark
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = UNet2DModel(**UNET).to(DEV).train()
    if channels_last: model = model.to(memory_format=torch.channels_last)
    ema = EMAModel(model.parameters(), decay=0.9999, use_ema_warmup=True, inv_gamma=1.0, power=0.75)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.99), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    params = list(model.parameters()); parts = {"forward": 0.0, "backward": 0.0, "optimizador": 0.0, "ema": 0.0}
    with Smi() as smi:
        for i in range(warmup + steps):
            if i == warmup: sync(); t0 = time.time(); smi.rows.clear()
            x0 = torch.randn(batch, 4, LAT, LAT, device=DEV); y = torch.randint(0, NUM_CLASSES + 1, (batch,), device=DEV)
            if channels_last: x0 = x0.to(memory_format=torch.channels_last)
            t = torch.sigmoid(torch.randn(batch, device=DEV)); tt = t.view(-1, 1, 1, 1); noise = torch.randn_like(x0)
            if breakdown: sync(); ta = time.time()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                pred = model((1 - tt) * x0 + tt * noise, t * 1000.0, class_labels=y).sample
            loss = F.mse_loss(pred.float(), noise - x0)
            if breakdown: sync(); tb = time.time()
            scaler.scale(loss).backward()
            if breakdown: sync(); tc = time.time()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if breakdown: sync(); td = time.time()
            ema.step(model.parameters())
            if breakdown:
                sync(); te = time.time()
                if i >= warmup:
                    for k, v in zip(parts, (tb - ta, tc - tb, td - tc, te - td)): parts[k] += v
        sync(); dt = time.time() - t0
    r = {"lote": batch, "fp16": amp, "channels_last": channels_last, "cudnn_benchmark": benchmark,
         "img_por_s": batch * steps / dt, "ms_por_paso": 1000 * dt / steps,
         "vram_asignada_GB": torch.cuda.max_memory_allocated() / 2**30, "vram_reservada_GB": torch.cuda.max_memory_reserved() / 2**30,
         **smi.mean()}
    if breakdown: r["ms_por_etapa"] = {k: 1000 * v / steps for k, v in parts.items()}
    del model, ema, opt; return r


@torch.no_grad()
def sample_bench(batch=64, nfe=50, guidance=3.0):
    """Euler con classifier-free guidance (dos evaluaciones por paso en un solo lote) y decodificacion."""
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = UNet2DModel(**UNET).to(DEV).eval()
    vae = AutoencoderKL.from_pretrained("StonyBrook-CVLab/sd-vae-ft-ema-path").to(DEV).eval()
    y = torch.zeros(batch, dtype=torch.long, device=DEV); y_null = torch.full_like(y, NUM_CLASSES)
    def net():
        z = torch.randn(batch, 4, LAT, LAT, device=DEV); ts = torch.linspace(1.0, 0.0, nfe + 1, device=DEV)
        for i in range(nfe):
            tb = torch.full((2 * batch,), float(ts[i]) * 1000.0, device=DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                c, u = model(torch.cat([z, z]), tb, class_labels=torch.cat([y, y_null])).sample.float().chunk(2)
            z = z + (ts[i + 1] - ts[i]) * (u + guidance * (c - u))
        return z
    def decode(z, half, chunk=8):
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            return torch.cat([vae.decode(z[i:i + chunk] / SCALE).sample.float().clamp(-1, 1) for i in range(0, batch, chunk)])
    net(); sync(); t0 = time.time(); z = net(); sync(); t_net = time.time() - t0
    z = torch.randn(batch, 4, LAT, LAT, device=DEV) * SCALE * 5      # latentes de escala parecida a los reales
    out = {"lote": batch, "pasos": nfe, "evaluaciones_de_red": 2 * nfe, "red_s": t_net, "red_ms_por_evaluacion_e_imagen": 1000 * t_net / (2 * nfe * batch)}
    for name, half, chunk in (("decoder_fp32_trozos8", False, 8), ("decoder_fp16_trozos8", True, 8), ("decoder_fp16_trozos32", True, 32)):
        decode(z, half, chunk); sync(); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); x = decode(z, half, chunk); sync()
        out[name] = {"s": time.time() - t0, "vram_asignada_GB": torch.cuda.max_memory_allocated() / 2**30, "nan": bool(torch.isnan(x).any())}
    x32 = decode(z, False); x16 = decode(z, True)
    out["diferencia_fp16_vs_fp32_niveles_de_gris"] = float(((x32 - x16).abs().mean() * 127.5))
    arr = ((x32.permute(0, 2, 3, 1) + 1) * 127.5).round().byte().cpu().numpy(); t0 = time.time()
    for im in arr: Image.fromarray(im).save(io.BytesIO(), format="PNG")
    out["guardar_png_s"] = time.time() - t0
    tot = t_net + out["decoder_fp32_trozos8"]["s"]
    out["img_por_s_red_mas_decoder_fp32"] = batch / tot; out["fraccion_decoder_fp32"] = out["decoder_fp32_trozos8"]["s"] / tot
    out["img_por_s_red_mas_decoder_fp16"] = batch / (t_net + out["decoder_fp16_trozos8"]["s"])
    return out


if __name__ == "__main__":
    RES["paso_desglosado"] = train_bench(breakdown=True); print(json.dumps(RES["paso_desglosado"], indent=1), flush=True)
    RES["entrenamiento"] = []
    for kw in (dict(), dict(amp=False), dict(channels_last=True), dict(benchmark=True), dict(channels_last=True, benchmark=True),
               dict(batch=32), dict(batch=128), dict(batch=256)):
        try: r = train_bench(**kw)
        except torch.cuda.OutOfMemoryError: r = {**kw, "error": "sin memoria"}
        RES["entrenamiento"].append(r); print(json.dumps(r), flush=True)
    RES["muestreo"] = sample_bench(); print(json.dumps(RES["muestreo"], indent=1), flush=True)
    path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "profiling_t4.json"
    open(path, "w").write(json.dumps(RES, indent=2)); print("escrito", path)
