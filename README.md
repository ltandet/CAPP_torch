# CAPP: Coverage-Aware Plug-in Purification

Reference implementation and supplementary resources for CAPP, a post-deployment federated repair framework that removes backdoor behaviour from a deployed model with a lightweight trainable plug-in.

Equation, table, section, and algorithm numbers refer to the accompanying manuscript.

## Scope of this supplementary archive

This archive is provided to document the method implementation, experiment configurations, attack definitions, and data-preparation procedures relevant to the manuscript and the reviewers' comments. It is supplementary research code, not a turnkey software distribution. Large model checkpoints and original third-party datasets are distributed separately as described below. The presence of a dataset configuration or preparation script does not imply that a complete end-to-end training pipeline for that dataset is included.

## 1. Overview

Federated learning enables collaborative model training without sharing raw client data. However, backdoor attacks can compromise the global model during training, leaving malicious behaviors in the deployed model.

We propose **Coverage-Aware Plug-in Purification (CAPP)**, a lightweight post-deployment federated repair framework designed to mitigate backdoor behaviors while preserving benign-task performance.

CAPP introduces three main components:

- **Lightweight plug-in repair:** A trainable plug-in is inserted into the frozen deployed model, avoiding full-model fine-tuning.
- **Coverage-aware client selection:** Repair clients are selected according to complementary class-wise data coverage.
- **Proxy-guided purification:** Selected clients optimize the plug-in using a multi-component purification objective without requiring the original trigger or attack-target class.

Only plug-in parameters are communicated and aggregated during federated repair, reducing communication overhead.

The framework is evaluated on three datasets:

- CIFAR-10
- GTSRB
- CICIoT2023

The reported plug-in parameter ratios range from 2.29% to 6.36% of the corresponding complete deployed models.

## 2. Method Overview

CAPP performs post-deployment repair while keeping the original feature extractor and classifier frozen.

For an input \(x\), the frozen backbone extracts a high-level representation:

$
z=f_{\theta}(x).
$
A lightweight trainable plug-in transforms the representation:

$
z'=P_{\omega}(z).
$

The repaired prediction is:

$
F_{\omega}(x)=h_{\phi}(P_{\omega}(f_{\theta}(x))).
$

Only the plug-in parameters \(\omega\) are optimized and communicated during federated repair.

For the image-classification implementation, the plug-in is a dimension-preserving, bias-free \(1\times1\) convolution with 262,144 trainable parameters. It is initialized as an identity transformation and does not introduce additional BatchNorm layers.

The server aggregates the selected clients' plug-in parameters using sample-size-weighted FedAvg.


## 3. Repository Structure

```text
CAPP_torch/
│
├── README.md                     this file
├── requirements.txt
│
├── attack/                       attack side: triggers, metrics, backbones
│   ├── __init__.py
│   ├── trigger.py                BadNets / grid / FBA (PGD + generator) triggers
│   ├── dba.py                    DBA: four sub-triggers, local poisoning, full-trigger ASR
│   ├── metrics.py                Eq. (27)-(29) and the per-attack DER references
│   ├── resnet_cifar.py           CIFAR ResNet backbones
│   ├── fba.yaml                  FBA record (Section 5.1)
│   ├── dba.yaml                  DBA record
│   └── badnets.yaml              BadNets record
│
├── checkpoints/
│   └── verify_model.py           evaluate a checkpoint under FBA / DBA / BadNets
│                                 (the .pth weights themselves are hosted on GitHub,
│                                  Section 8)
│
├── configs/                      one experiment configuration per dataset
│   ├── cifar10_main.yaml
│   ├── gtsrb.yaml
│   ├── ciciot2023.yaml
│   └── availability_table14.yaml
│
├── data/                         dataset preparation and partitioning
│   ├── PARTITION_SELECTION_IDS.md
│   ├── cifar10_partition.py
│   ├── download_gtsrb.py
│   ├── gtsrb_prepare.py
│   └── ciciot_prepare.py
│
└── def/                          method implementation
    ├── load_config.py            YAML to command-line bridge
    ├── train_snpd_plug_and_eval.py   Algorithm 1 entry: repair loop, FedAvg, scoring
    ├── s_npd.py                      plug-in, TPGD, purification loss (Eq. 13-19)
    ├── def_client.py                 partition and coverage-aware selection (Eq. 9-12)
    └── plug_optimizer.py             optimizers restricted to plug-in parameters
```

`def/` is not an importable package name (`def` is a Python keyword), so the scripts add that directory to `sys.path` and import its modules directly. All paths in the code are resolved relative to the repository root.

### Where each component lives

Four files carry the method. They are the code a reader needs in order to check the manuscript against the implementation:

| File | Role | What it contains |
|---|---|---|
| `def/train_snpd_plug_and_eval.py` | core | Algorithm 1: the repair loop, plug-in loading, sample-size-weighted FedAvg, metric reporting |
| `def/s_npd.py` | core | Plug-in module, proxy target (Eq. 13), TPGD (Eq. 14), the four-term loss (Eq. 16-19), the training epoch |
| `def/def_client.py` | core | Dirichlet partition, coverage definition (Eq. 9-10), the selection objective (Eq. 11) and its greedy solver (Eq. 12) |
| `def/plug_optimizer.py` | core | SGD/Adam restricted to plug-in parameters; fixes momentum and weight decay |

Everything else is configuration or auxiliary: `attack/` holds the three attacks and the metric definitions (Eq. 27-29), `data/` the dataset preparation and partitioning scripts, `configs/` the per-dataset settings, `checkpoints/verify_model.py` the standalone checkpoint evaluator.

| Paper component | File | Entry symbol | Reference |
|---|---|---|---|
| Repair loop end to end | `def/train_snpd_plug_and_eval.py` | `main`, `_run_repair` | Algorithm 1 |
| Purification loss | `def/s_npd.py` | `purification_losses` | Eq. (15)–(19) |
| Proxy target, TPGD | `def/s_npd.py` | `compute_proxy_targets`, `TPGD` | Eq. (13), (14) |
| Plug-in module | `def/s_npd.py` | `PlugLayer`, `ResNetWithNPD` | Section 4 |
| Client selection | `def/def_client.py` | `greedy_select_k_clients_for_class_coverage`, `selection_objective` | Eq. (9)–(12) |
| FedAvg | `def/train_snpd_plug_and_eval.py` | `_fedavg_plug` | Eq. (20), (21) |
| Optimizer | `def/plug_optimizer.py` | `build_plug_optimizer` | Table 3 |
| Attacks | `attack/trigger.py`, `attack/dba.py` | `badnets_trigger`, `make_fba_trigger`, `apply_dba_full_trigger` | Section 5.1 |
| Metrics | `attack/metrics.py` | `clean_accuracy`, `attack_success_rate`, `defense_effectiveness` | Eq. (27)–(29) |
| Data preparation | `data/*.py`, `data/PARTITION_SELECTION_IDS.md` | `fit_preprocess`, `split_train_val`, `verify_partition` | Section 5.1 |
| Hyperparameters | `configs/*.yaml` | — | Table 3, Table 4 |

The plug-in parameter count is printed at start-up, so it can be checked against the manuscript without reading the code:

```text
Parameters: total=11436106 plug-in=262144 ratio=2.29%
```

## 4. Environment Setup

### Install dependencies

```bash
pip install -r requirements.txt
```

The pinned versions are PyTorch 2.7.1 (CUDA 11.8 build), torchvision 0.22.1, NumPy 2.3.5, pandas 2.3.2, Matplotlib 3.10.6, PyYAML 6.0.2, tqdm 4.67.1, Pillow 11.3.0 and OpenCV.

`requirements.txt` points at the PyTorch CUDA 11.8 package index. Please ensure that the installed CUDA-compatible PyTorch environment matches your hardware and driver configuration.

## 5. Dataset Preparation

The experiments use CIFAR-10, GTSRB, and CICIoT2023. The federated protocol uses 100 clients, a Dirichlet partition controlled by the run seed, and a 10-client trusted-client selection budget. Dataset-specific partition and selection details are recorded in `data/PARTITION_SELECTION_IDS.md`.

For the comparative evaluation reported in the manuscript, **all five methods (CAPP, Plug-in-FT, Plug-in-AT, AdaBoB, and DiffGM) follow the same 85% training / 15% validation protocol**. The split is made within each client's training shard, stratified by class where applicable, and uses the same saved indices across methods for a given dataset, partition seed, and Dirichlet concentration. The official test split remains separate and is reserved for final evaluation.

### CIFAR-10

The training script can download CIFAR-10 automatically. The default data directory is `./data`.

Images are transformed using `ToTensor()` and therefore lie in the range \([0,1]\).

Example partition preparation:

```bash
python data/cifar10_partition.py \
    --data_root data_files/cifar10 \
    --num_clients 100 \
    --dirichlet_alpha 0.1 \
    --seed 2024 \
    --download
```

The trainer can draw a Dirichlet partition with `def_client.dirichlet_split` using `--dirichlet_alpha` and `--random_seed`. Alternatively, `--split_indices` loads a previously saved partition and checks that it covers the training samples. Use the same partition file and the same per-client train/validation indices for every method in a matched comparison. The partition is Non-IID at the concentration values swept in Table 4.

### GTSRB

Download and prepare the GTSRB dataset:

```bash
python data/download_gtsrb.py

python data/gtsrb_prepare.py \
    --data_root <extracted-gtsrb> \
    --num_clients 100 \
    --dirichlet_alpha 0.1 \
    --seed 2024 \
    --val_ratio 0.15 \
    --final_eval
```

The download script provides the dataset download procedure but does not automatically extract the downloaded archive.

`--val_ratio` carves the validation set out of the training data using the shared `def_client.split_train_val` rule. For the manuscript's comparative protocol, set it to `0.15`; the remaining 85% is used for local training. `--final_eval` builds the official test loader separately after the run. The official test loader must not be passed to the training loop, client-selection procedure, or checkpoint-selection logic.

### CICIoT2023

The dataset can be obtained from the Canadian Institute for Cybersecurity:

https://www.unb.ca/cic/datasets/iotdataset-2023.html

Prepare the data using:

```bash
python data/ciciot_prepare.py \
    --csv_dir <CICIoT-csv-dir> \
    --num_clients 100 \
    --dirichlet_alpha 0.1 \
    --seed 2024 \
    --save_preprocess preprocess.json
```

The original dataset files are not included in this repository. Users should obtain them from their official source and follow the corresponding data preparation instructions.

The label map, the per-column categorical encoders and the standardisation statistics are fitted on the training split only, then applied unchanged to the evaluation split; `--save_preprocess` writes them to one JSON so an evaluation script can replay the exact feature vector without refitting. All three preparation scripts accept `--help` for the full option list.

## 6. Reproducing the CIFAR-10 Main Experiment

The released training implementation provided in this archive covers the CIFAR-10 ResNet18 CAPP repair pipeline. The GTSRB and CICIoT2023 preparation scripts and dataset configurations are included as supporting materials; this statement does not imply that a complete end-to-end CAPP training entry for those datasets is included.

The comparison methods (Plug-in-FT, Plug-in-AT, AdaBoB, and DiffGM) are named here to document the shared experimental data protocol. Their complete independent implementations are not claimed to be included in this archive unless the corresponding source files are explicitly listed in the repository structure.

The main configuration is:

`configs/cifar10_main.yaml`

Its principal settings include:

| Parameter | Value |
|---|---:|
| Communication rounds | 60 |
| Local epochs | 4 |
| Batch size | 128 |
| Learning rate | 0.025 |
| Repair-client budget \(K_s\) | 10 |
| Realized repair set \(|S|\) | 3–5 |
| Coverage threshold | 0.05 |
| Random seeds | 2024, 2025, 2026 |
| Dirichlet concentration | 0.1, 0.3, 0.5, 0.7, 1.0 |

### Rounds, local epochs and the selection period

Three different schedules appear in the manuscript, and they use the same letter only by coincidence of notation. Table 3 is the single source for the main setting:

| Setting | Rounds | Local epochs | Where it applies |
|---|---:|---:|---|
| Main CAPP repair | 60 | 4 | Table 3; every CIFAR-10 and GTSRB table except the DBA one |
| DBA repair | 80 | 3 | Table 3, DBA-specific schedule (Table 9) |
| NPFL comparison | 72 | 1 | Table 6 comparison budget |
| Table 14 selection study | 60 | 4 | same repair budget; only the availability policy changes |

Local epochs per round is `E = 4` wherever it is reported for CAPP (Table 3, and again in the text as "four local epochs" in the Table 14 discussion). `E = 3` belongs to the DBA run and `E = 1` to the NPFL baseline; neither is the CAPP setting. The number five in the availability study is a *selection period*, not an epoch count: the two dynamic policies re-run Eq. (11) every five communication rounds over the same 50 online clients. No configuration anywhere sets E to five, and the trainer default (`--fed_local_epochs 4`) matches Table 3.

`configs/gtsrb.yaml` and `configs/ciciot2023.yaml` record the settings used for those two datasets. The manuscript does not report a separate round count or local-epoch count for them, so both files leave those two keys unset and the Table 3 defaults apply.

### Run an experiment

Execute the following command from the repository root:

```bash
python def/train_snpd_plug_and_eval.py \
    --config configs/cifar10_main.yaml \
    --poisoned_ckpt checkpoints/poisoned_resnet18.pth \
    --num_workers 0 \
    --device 0 \
    --run_tag main_r60_a0.1_s2024 \
    --fed_metrics_csv logs/main_r60_a0.1_s2024.csv \
    --save_combined checkpoints/main_r60_a0.1_s2024.pth
```

The example corresponds to \(\alpha=0.1\) and seed 2024. It starts from the contaminated checkpoint `checkpoints/poisoned_resnet18.pth`, which is not bundled in this archive; Section 8 gives the download location.

To run other configurations, override `--dirichlet_alpha` and `--random_seed`:

- Dirichlet concentration: 0.1, 0.3, 0.5, 0.7, and 1.0 (the five settings of Table 4).
- Random seeds: 2024, 2025, and 2026.

The command-line arguments override the corresponding configuration-file settings.

**Data protocol:** one Dirichlet draw per (alpha, seed) fixes the client partition, and the repair set is selected from that partition. The partition and its per-client training/validation cut can be written to a record and replayed exactly:

```bash
python data/cifar10_partition.py --dirichlet_alpha 0.1 --seed 2024 --save partition_a0.1_s2024.json
python def/train_snpd_plug_and_eval.py --config configs/cifar10_main.yaml --split_indices partition_a0.1_s2024.json
```

**Shared 85/15 protocol:** For every method in the manuscript comparison (CAPP, Plug-in-FT, Plug-in-AT, AdaBoB, and DiffGM), the same client partition and per-client 85/15 training-validation indices must be used. The 85% training portion is available for gradient-based local updates. The 15% validation portion is reserved for the validation purpose specified by the experimental protocol and must not contribute gradients or client-selection statistics. Do not independently redraw the split for different methods.

The partition and per-client split should be saved and replayed for each matched `(dataset, alpha, seed)` setting. Client indices must cover the original training set without overlap; within each client, its training and validation subsets must be disjoint and remain inside that client's shard. The official test split is separate and must not enter partitioning, training, client selection, hyperparameter tuning, or checkpoint selection.

**CAPP checkpoint protocol:** The main CAPP setting uses the prescribed 60 communication rounds and 4 local epochs (Table 3). Unless the manuscript explicitly specifies validation-based checkpoint selection for a particular experiment, use the checkpoint defined by the fixed training budget; do not introduce early stopping or select a checkpoint using test metrics. The test set is reserved for final performance evaluation.

## 7. Checkpoint Evaluation

The repository provides:

`checkpoints/verify_model.py`

This script evaluates the released CIFAR-10 checkpoints. The weights are not contained in this archive; Section 8 says where to download them and where to place them so that the paths below resolve.

### Evaluate the contaminated model

```bash
python checkpoints/verify_model.py \
    --ckpt checkpoints/poisoned_resnet18.pth \
    --attack fba \
    --fba_ae_ckpt <fba-generator>.pth \
    --device 0 \
    --batch_size 128
```

### Evaluate a repaired checkpoint

```bash
python checkpoints/verify_model.py \
    --ckpt checkpoints/final_main_v2_fedavg_a0.1_s2025.pth \
    --attack fba \
    --fba_ae_ckpt <fba-generator>.pth \
    --device 0
```

### Evaluate the DBA checkpoint

```bash
python checkpoints/verify_model.py \
    --ckpt checkpoints/cifar10_dba_fedavg.pth \
    --attack dba \
    --device 0
```

### Evaluate a BadNets checkpoint

```bash
python checkpoints/verify_model.py \
    --ckpt <badnets-checkpoint>.pth \
    --attack badnets \
    --device 0
```

The evaluator supports all three evaluated attacks. Clean ACC and ASR use Eq. (27) and Eq. (28); DER uses Eq. (29) against the reference of the attack being scored.

**Trigger construction.** The three triggers differ in geometry and in whether they depend on the input, so they are listed explicitly:

| Attack | Trigger | Poisoning | Target |
|---|---|---|---|
| FBA | input-dependent, full resolution: single-step PGD (budget \(4/255\), step \(4/255\), one iteration) plus \(4/255\cdot\tanh(\mathrm{AE}(x))\) added to the perturbed image | 20% of local samples during contaminated training; generator optimised 30 iterations per malicious session | class 0 |
| DBA | four non-overlapping \(2\times2\) white blocks at value 1.0, at `[0:2, 0:2]`, `[0:2, 28:30]`, `[28:30, 0:2]`, `[28:30, 28:30]` | one component per compromised client, assigned cyclically by client index, injected into 20% of its local samples | class 0 |
| BadNets | one \(4\times4\) white patch at value 1.0, bottom-right corner | 20% of local samples | class 0 |
| grid | fixed \(3\times3\) patch at value 1.0, top-left | legacy setting, kept only for `--attack grid` | class 0 |

For DBA the training-time trigger is one block per client while the evaluation applies all four, which is what makes the attack distributed; `evaluate_dba_asr` always applies the complete trigger. For FBA the generator weights are not part of the released checkpoints, so they must be supplied with `--fba_ae_ckpt`; without them the script refuses to score rather than silently measuring the weaker PGD-only trigger, and `--fba_pgd_only` requests that weaker variant explicitly. The manuscript does not specify the BadNets patch geometry, so the setting recorded in `attack/badnets.yaml` is used.

**ASR denominator.** `N_trigger` counts the triggered test samples whose ground-truth label is not the target class, and the numerator is restricted to the same subset. A triggered sample that already belongs to the target class would otherwise count as a success by construction, which floors the metric at the target-class share of the test set (1/10 on CIFAR-10, 1/43 on GTSRB). The reported post-repair values are below those floors, so Eq. (28) is realised with the target-class samples excluded from numerator and denominator; `checkpoints/verify_model.py` prints the denominator and the sample counts next to the score.

**DER reference.** Each attack is scored against the contaminated model of the same attack, not against one fixed pair:

| Attack | Pre-repair Clean ACC | Pre-repair ASR | Source |
|---|---:|---:|---|
| FBA | 79.11 | 91.53 | Table 5, *Contaminated FedAvg* |
| DBA | 73.15 | 97.22 | Table 9, *DBA-contaminated* |
| BadNets | 74.57 | 97.02 | Table 6, *BadNets-FL (initial)* |

`--der_acc_before` and `--der_asr_before` override the table with a measurement from the same checkpoint.

**Shared test set.** Every checkpoint is scored on the same CIFAR-10 test split, built once with the same `ToTensor` transform the trainer uses (inputs in \([0,1]\), no normalization), so Clean ACC values are directly comparable across models. The test split is read only for scoring; it plays no role in training, client selection, or checkpoint choice.

## 8. Released Checkpoints

Model weights are large binaries, so they are hosted with the project's GitHub repository rather than shipped inside this archive. Download them from:

```text
https://github.com/ltandet/CAPP_torch
```

The GitHub repository is the distribution location for the listed CIFAR-10 checkpoint files. The supplementary ZIP itself does not bundle these large binary weights. The release is described as containing the following five CIFAR-10 checkpoints:

| Checkpoint | Description |
|---|---|
| `poisoned_resnet18.pth` | Contaminated CIFAR-10 FBA ResNet18 model |
| `cifar10_dba_fedavg.pth` | CIFAR-10 DBA FedAvg checkpoint |
| `final_main_v2_fedavg_a0.1_s2024.pth` | Historical repaired checkpoint, seed 2024 |
| `final_main_v2_fedavg_a0.1_s2025.pth` | Historical repaired checkpoint, seed 2025 |
| `final_main_v2_fedavg_a0.1_s2026.pth` | Historical repaired checkpoint, seed 2026 |

Place the downloaded files in `checkpoints/`; the commands in Section 7 and the `artifacts.poisoned_model` entry of `attack/fba.yaml` then resolve without further editing. The repository tracks `checkpoints/*.pth` through Git LFS (`.gitattributes`), so a clone pulls the weights through `git lfs install` rather than plain Git.

The FBA generator checkpoint is a separate artifact from the five classifier checkpoints listed above. It is not included in this supplementary ZIP. If the generator is made available by the repository owner, download it separately and pass its path through `--fba_ae_ckpt`. Without the generator checkpoint, the evaluator cannot reproduce the full input-dependent FBA trigger; the explicitly requested `--fba_pgd_only` mode evaluates a different, weaker trigger and must not be reported as the full FBA result.



## 9. License

No open-source license is asserted by this supplementary archive. Reuse and redistribution permissions remain subject to the repository owner's and any relevant third-party rights holders' terms. Please contact the corresponding author or repository owner for permission where required.
