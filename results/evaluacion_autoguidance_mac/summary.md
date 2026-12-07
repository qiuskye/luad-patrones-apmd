# Resumen unet_fm

| metrica | valor |
|---|---|
| fid | 15.3893 |
| kid | 0.0107 |
| precision | 0.8034 |
| recall | 0.6400 |
| density | 0.8317 |
| coverage | 0.8628 |
| dcr_ratio | 1.0242 |
| fd_pathology | 16.3690 |
| kid_pathology | 0.0290 |
| dcr_ratio_pathology | 1.4063 |
| suelo real-vs-real FID / KID (n=2792) | 6.73 / -0.0000 |
| n sinteticos / n reales | 2792 / 7135 |
| guia (barrido): escala / t_max | 1.25 / 1.0 |
| solo galeria (n=558): FID / suelo / precision / recall | 31.87 / 22.66 / 0.835 / 0.746 |

| decoder VAE | PSNR | SSIM | FID recon | KID recon |
|---|---|---|---|---|
| stabilityai/sd-vae-ft-mse | 24.59 | 0.598 | 21.42 | 0.0170 |
| StonyBrook-CVLab/sd-vae-ft-ema-path (usado) | 23.40 | 0.557 | 16.64 | 0.0110 |

| patron | n_real | FID | FID suelo | KID | KID suelo | precision | recall |
|---|---|---|---|---|---|---|---|
| lepidic | 1176 | 27.23 | 27.79 | 0.0103 | -0.0002 | 0.766 | 0.710 |
| acinar | 1638 | 27.49 | 24.01 | 0.0124 | 0.0001 | 0.798 | 0.642 |
| papillary | 1202 | 26.55 | 28.31 | 0.0099 | -0.0001 | 0.831 | 0.679 |
| micropapillary | 564 | 36.62 | 39.17 | 0.0153 | -0.0009 | 0.766 | 0.729 |
| solid | 2555 | 24.74 | 13.98 | 0.0144 | -0.0001 | 0.817 | 0.610 |