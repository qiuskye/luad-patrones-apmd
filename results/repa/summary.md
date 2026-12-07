# Resumen dit_fm

| metrica | valor |
|---|---|
| fid | 21.2407 |
| kid | 0.0166 |
| precision | 0.8130 |
| recall | 0.5437 |
| density | 0.7919 |
| coverage | 0.7883 |
| dcr_ratio | 1.0188 |
| fd_pathology | 19.9626 |
| kid_pathology | 0.0356 |
| dcr_ratio_pathology | 1.4593 |
| suelo real-vs-real FID / KID (n=2792) | 6.73 / -0.0000 |
| n sinteticos / n reales | 2792 / 7135 |
| guia (barrido): escala / t_max | 1.5 / 1.0 |
| solo galeria (n=558): FID / suelo / precision / recall | 37.22 / 22.66 / 0.857 / 0.579 |

| decoder VAE | PSNR | SSIM | FID recon | KID recon |
|---|---|---|---|---|
| stabilityai/sd-vae-ft-mse | 24.59 | 0.598 | 21.42 | 0.0170 |
| StonyBrook-CVLab/sd-vae-ft-ema-path (usado) | 23.40 | 0.557 | 16.64 | 0.0110 |

| guia@t_max | FID | precision | recall | DCR | rank |
|---|---|---|---|---|---|
| 1.0@1.0 | 51.20 | 0.882 | 0.616 | 1.015 | 4.50 |
| 1.5@1.0 | 49.76 | 0.871 | 0.627 | 1.006 | 2.75 |
| 1.5@0.75 | 50.77 | 0.867 | 0.638 | 1.026 | 4.25 |
| 2.0@1.0 | 51.03 | 0.853 | 0.616 | 0.998 | 4.50 |
| 2.0@0.75 | 50.56 | 0.839 | 0.670 | 1.013 | 3.50 |
| 3.0@1.0 | 56.56 | 0.860 | 0.634 | 1.004 | 4.25 |
| 3.0@0.75 | 50.60 | 0.810 | 0.728 | 1.019 | 4.25 |

| patron | n_real | FID | FID suelo | KID | KID suelo | precision | recall |
|---|---|---|---|---|---|---|---|
| lepidic | 1176 | 39.36 | 27.79 | 0.0284 | -0.0002 | 0.782 | 0.654 |
| acinar | 1638 | 35.97 | 24.01 | 0.0236 | 0.0001 | 0.822 | 0.455 |
| papillary | 1202 | 33.91 | 28.31 | 0.0185 | -0.0001 | 0.792 | 0.555 |
| micropapillary | 564 | 45.65 | 39.17 | 0.0290 | -0.0009 | 0.821 | 0.528 |
| solid | 2555 | 31.59 | 13.98 | 0.0227 | -0.0001 | 0.807 | 0.462 |