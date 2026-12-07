# Data scripts

Scripts only. This folder does not store CIFAR-10, GTSRB, or CICIoT2023.

The client partition is `def/def_client.py` `dirichlet_split`: for each class, draw one symmetric Dirichlet vector of length 100 and allocate that class with a multinomial draw. `numpy` is seeded with the run seed before the split. Empty clients are repaired by moving one sample from the largest client. Paper client count is 100. Concentration values used in the paper are 0.1, 0.3, 0.5, 0.7, and 1.0. The main CAPP table uses 0.1, 0.3, and 0.5 with seeds 2024, 2025, and 2026.

| Script | Role |
| --- | --- |
| `cifar10_partition.py` | torchvision CIFAR-10 download (`--download`) and the training-set partition. `--save` writes indices; omitting it is a dry run. |
| `download_gtsrb.py` | Prints the official GTSRB zip URLs. `--download` fetches them. |
| `gtsrb_prepare.py` | Reads an extracted GTSRB tree and partitions it. Default `--num_clients 100`, `--dirichlet_alpha 0.1`, `--seed 2024`. |
| `ciciot_prepare.py` | CICIoT2023 CSV cleaning, train/test split, train-only standardization, then the same Dirichlet partition. |

CIFAR-10 images are 32x32 with `ToTensor()` only (values in [0, 1]). No extra normalization.

GTSRB is read from the extracted training CSVs (`ClassId` 0..42) and resized to 32x32 by `gtsrb_prepare.py`. There is no automatic unzip step.

CICIoT2023 is not fetched by a script. The files are the multi-part CSVs from the Canadian Institute for Cybersecurity (https://www.unb.ca/cic/datasets/iotdataset-2023.html). Put them in `data_files/CICIoT2023/` and run `ciciot_prepare.py`. The script drops id/timestamp-like columns, factorizes leftover categorical columns, drops non-finite rows, holds out `--test_ratio` (default 0.2) stratified by label, standardizes with the training-set mean and variance, and partitions the training labels. The FBA feature trigger used later sets feature dimensions 0, 1, and 2 to 3.0; that is an evaluation setting in `attack/fba.yaml`, not part of this preprocessing.

```
python data/cifar10_partition.py --data_root <cifar-root> --num_clients 100 --dirichlet_alpha 0.1 --seed 2024
python data/gtsrb_prepare.py --data_root <extracted-gtsrb> --num_clients 100 --dirichlet_alpha 0.1 --seed 2024
python data/ciciot_prepare.py --csv_dir <CICIoT-csv-dir> --num_clients 100 --dirichlet_alpha 0.1 --seed 2024
```
