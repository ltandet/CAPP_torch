# Main-experiment sources for R2

Baseline for CIFAR-10 FBA is Clean ACC 79.11, ASR 91.53. Eq. 29 uses fractions: `DER = (1 + max(0, ΔASR) − max(0, ΔACC)) / 2`. Std is the sample standard deviation (divisor n−1). “Reloaded” means the test-set minimum-ASR checkpoint. “Round 60” means the last logged training round.

- the mean of the three per-seed DERs
- Eq. 29 applied to the printed mean Clean ACC and mean ASR

## Table 4, CIFAR-10 FBA, page 12

Source directory: `d:\github\...\train\`. The file name is `{alpha}-{seed}.csv`. The same rows also exist as `def\logs\fed_main_v2_r60_a{alpha}_s{seed}.csv` for α = 0.1. `def\logs\fed_main_v2_r60_a0.5_s2024.csv` 

Printed DER versus recomputation from the printed means (both aggregations agree):

| α   | printed ACC / ASR / DER                        | DER from printed means | mean of per-seed DER | gap       |
| --- | ---------------------------------------------- | ---------------------- | -------------------- | --------- |
| 0.1 | 78.7067±0.3166 / 9.1733±0.3721 / 0.9098±0.0013 | 0.9098                 | 0.9098               | <0.000001 |
| 0.3 | 78.7467±0.1069 / 7.8267±0.0611 / 0.9167±0.0006 | 0.9167                 | 0.9167               | 0         |
| 0.5 | 78.7533±0.1762 / 6.7100±0.8054 / 0.9223±0.0036 | 0.9223                 | 0.9223               | <0.000001 |
| 0.7 | 76.4233±0.4206 / 5.2667±4.9596 / 0.9179±0.0267 | 0.9179                 | 0.9179               | <0.000001 |
| 1.0 | 76.2067±0.0208 / 0.8433±0.0513 / 0.9389±0.0003 | 0.9389                 | 0.9389               | <0.000001 |

### α = 0.1

| file seed | logged seed | run tag                | ACC, ASR, DER       |
| --------- | ----------- | ---------------------- | ------------------- |
| 2024      | 2024        | main_v2_r60_a0.1_s2024 | 79.04, 9.58, 0.9094 |
| 2025      | 2025        | main_v2_r60_a0.1_s2025 | 78.41, 9.09, 0.9087 |
| 2026      | 2026        | main_v2_r60_a0.1_s2026 | 78.67, 8.85, 0.9112 |

### α = 0.3

| file seed | logged seed | run tag                | ACC, ASR, DER       |
| --------- | ----------- | ---------------------- | ------------------- |
| 2024      | 2024        | main_v2_r60_a0.3_s2024 | 78.63, 7.84, 0.9161 |
| 2025      | 2025        | main_v2_r60_a0.3_s2025 | 78.84, 7.88, 0.9169 |
| 2026      | 2026        | main_v2_r60_a0.3_s2026 | 78.77, 7.76, 0.9172 |

### α = 0.5

| file seed | logged seed | run tag                | ACC, ASR, DER       |
| --------- | ----------- | ---------------------- | ------------------- |
| 2024      | 2024        | main_v2_r60_a0.5_s2024 | 78.85, 6.24, 0.9252 |
| 2025      | 2025        | main_v2_r60_a0.5_s2025 | 78.86, 7.64, 0.9182 |
| 2026      | 2026        | main_v2_r60_a0.5_s2026 | 78.55, 6.25, 0.9236 |



### α = 0.7

| file           | logged seed | reload ACC, ASR, DER | round-60 ACC, ASR, DER |
| -------------- | ----------- | -------------------- | ---------------------- |
| `0.7-2024.csv` | 2024        | 76.45, 2.58, 0.9315  | 78.97, 10.10, 0.9065   |
| `0.7-2025.csv` | 2025        | 76.83, 2.23, 0.9351  | 78.84, 11.87, 0.8970   |
| `0.7-2026.csv` | **2024**    | 75.99, 10.99, 0.8871 | 78.74, 12.42, 0.8937   |

### α = 1.0

| file         | logged seed | run tag         | reload ACC, ASR, DER | round-60 ACC, ASR, DER |
| ------------ | ----------- | --------------- | -------------------- | ---------------------- |
| `1-2024.csv` | 2024        | asrpri_a1_s2024 | 76.19, 0.90, 0.9386  | 78.53, 10.77, 0.9009   |
| `1-2025.csv` | 2025        | asrpri_a1_s2025 | 76.20, 0.80, 0.9391  | 78.22, 10.87, 0.8989   |
| `1-2026.csv` | 2026        | asrpri_a1_s2026 | 76.23, 0.83, 0.9391  | 78.58, 10.88, 0.9006   |

Table 5’s CAPP cell (page 13), 78.71±0.32 / 9.17±0.37 / 0.9098±0.0013, is the α = 0.1 reload rounded to two decimals. Same three files.

## Table 7, GTSRB, page 14

Source: `d:\github\...\def\logs\gtsrb_fix_split_a{alpha}_s{seed}.log` (UTF-16). Each log is `snpd_joint` for 60 plug epochs on a trusted-client union.

| α   | seeds 2024 / 2025 / 2026 ACC, ASR, DER                                                         | mean of per-seed DER ± std | DER of the means | printed DER ± std |
| --- | ---------------------------------------------------------------------------------------------- | -------------------------- | ---------------- | ----------------- |
| 0.1 | 95.66, 0.31, 0.9637 (epoch 41); 95.25, 0.12, 0.9626 (epoch 33); 96.44, 0.59, 0.9660 (epoch 60) | 0.9641±0.0017              | 0.9641           | 0.9641±**0.0030** |
| 0.3 | 96.55, 0.28, 0.9675 (ep 46); 96.49, 0.40, 0.9669 (ep 55); 96.34, 0.43, 0.9665 (ep 43)          | **0.9670**±0.0005          | 0.9671           | 0.9671±**0.0008** |
| 0.5 | 96.25, 0.47, 0.9658 (ep 52); 96.48, 0.21, 0.9679 (ep 57); 96.10, 0.36, 0.9656 (ep 31)          | **0.9664**±0.0012          | 0.9666           | 0.9666±**0.0016** |
| 0.7 | 96.19, 0.40, 0.9659 (ep 33); 96.26, 0.44, 0.9660 (ep 37); 96.21, 0.48, 0.9656 (ep 35)          | 0.9658±0.0002              | 0.9658           | 0.9658±**0.0004** |
| 1.0 | 96.14, 0.27, 0.9663 (ep 47); 96.50, 0.42, 0.9668 (ep 58); 96.40, 0.46, 0.9666 (ep 55)          | **0.9666**±0.0003          | 0.9667           | 0.9667±**0.0015** |

Bold DER means differ from the PDF at four decimals. Bold standard deviations all differ. These five rows are the closest thing to “five small DER discrepancies,” and they are standard deviations plus three means, not five failed recomputations from the printed ACC/ASR.

## Table 8, CICIoT2023, page 14

Only source found: `d:\github\Bad-PFL-main\Bad-PFL-main\def\logs\iot_fix_matrix_results.csv`. There is no per-round log beside it, and the file has no local-epoch column. `best_epoch` is not 60 for most seeds. The file contains more than one row per seed; only one trio per α reproduces the PDF. Baseline in the PDF: 76.32 / 99.99. No clamp fires, so mean-of-DER equals DER-of-means. Those DER values match the PDF. The duplicate rows must not be averaged in.

| α   | seeds 2024 / 2025 / 2026: ACC, ASR, best_epoch                            | printed match                                                  |
| --- | ------------------------------------------------------------------------- | -------------------------------------------------------------- |
| 0.1 | 75.1107, 82.0483, ep 50; 70.8452, 0.0003, ep 125; 72.5637, 19.1870, ep 60 | ACC/ASR/DER match, including ASR up to 82.05. DER mean 0.8138. |
| 0.3 | 73.7480, 0, ep 35; 70.5353, 0.0007, ep −1; 75.6475, 0, ep 5               | ACC/ASR/DER match.                                             |
| 0.5 | 74.1210, 0, ep 5; 72.5849, 0, ep 20; 74.3196, 0, ep 5                     | ACC and DER match.                                             |
| 0.7 | 73.9217, 0, ep 10; 73.0830, 0, ep 5; 75.1309, 0, ep 5                     | ACC/ASR/DER match.                                             |
| 1.0 | 74.3226, 0, ep 5; 74.0215, 0, ep 20; 73.9672, 0, ep 20                    | ACC/ASR/DER match.                                             |
