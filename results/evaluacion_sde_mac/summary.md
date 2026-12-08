# Resumen unet_fm

| metrica | valor |
|---|---|
| fid | 15.1857 |
| kid | 0.0103 |
| precision | 0.8012 |
| recall | 0.6708 |
| density | 0.8218 |
| coverage | 0.8625 |
| dcr_ratio | 1.0235 |
| fd_pathology | 15.2459 |
| kid_pathology | 0.0265 |
| dcr_ratio_pathology | 1.3873 |
| suelo real-vs-real FID / KID (n=2792) | 6.73 / -0.0000 |
| n sinteticos / n reales | 2792 / 7135 |
| guia (barrido): escala / t_max | 1.25 / 1.0 |
| solo galeria (n=558): FID / suelo / precision / recall | 32.14 / 22.66 / 0.860 / 0.765 |

| decoder VAE | PSNR | SSIM | FID recon | KID recon |
|---|---|---|---|---|
| stabilityai/sd-vae-ft-mse | 24.59 | 0.598 | 21.42 | 0.0170 |
| StonyBrook-CVLab/sd-vae-ft-ema-path (usado) | 23.40 | 0.557 | 16.64 | 0.0110 |

| patron | n_real | FID | FID suelo | KID | KID suelo | precision | recall |
|---|---|---|---|---|---|---|---|
| lepidic | 1176 | 26.63 | 27.79 | 0.0092 | -0.0002 | 0.804 | 0.728 |
| acinar | 1638 | 27.55 | 24.01 | 0.0124 | 0.0001 | 0.794 | 0.697 |
| papillary | 1202 | 26.91 | 28.31 | 0.0108 | -0.0001 | 0.823 | 0.655 |
| micropapillary | 564 | 35.60 | 39.17 | 0.0144 | -0.0009 | 0.777 | 0.736 |
| solid | 2555 | 24.30 | 13.98 | 0.0142 | -0.0001 | 0.824 | 0.632 |