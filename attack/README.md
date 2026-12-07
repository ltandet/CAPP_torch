# Evaluation settings

Manuscript construction and repair budgets are in `configs/attacks/` (`fba.yaml`, `dba.yaml`, `badnets.yaml`). The mismatch list is `configs/README.md`. The files in this folder are the evaluation paths used by `checkpoints/verify_model.py`. They do not contain attack-training code.

The third model is BadNets. The manuscript's main repair sections use FBA and DBA. BadNets is the remaining tabulated attack (the Neural Polarizer diagnostic comparison). BPRA is a repair-time poison protocol in the robustness experiment, not a third trigger.

Checkpoints stay in the original repository. They are not copied here.

| Setting | Checkpoint in the original repo | Clean ACC | ASR | How it is evaluated |
| --- | --- | --- | --- | --- |
| FBA, CIFAR-10 | `def/poisoned_resnet18.pth` | 79.11 | 91.53 | `checkpoints/verify_model.py --attack fba`. Grid trigger, left-top 3x3, value 1, target class 0, poison ratio 1. |
| DBA, CIFAR-10 | `def/attacks_413/models/poison/cifar10_dba_fedavg_a01_m10_pr20_s2024_paper.pth` | 73.15 | 97.22 | `checkpoints/verify_model.py --attack dba`. Four 2x2 corner patches. ASR drops target-class test images. |
| BadNets, CIFAR-10 | `def/attacks_413/models/badnets_fedavg_a01_m10_pr20_s2024_paper.pth` | 74.57 | 97.02 | Original repo `apply_badnets_trigger` (bottom-right 4x4). Not inlined in `verify_model.py`. The pair is the previously recorded contaminated point, not a new measurement. |

`def/model/fba_avg_a01_m10_f1_s2024_r300_paper.pth` and `def/model/dba_fedavg_a01_m10_pr20_s2024_r300_paper.pth` are different training runs. They are not the rows above.

FBA on GTSRB uses the same repair evaluation path as CIFAR-10 FBA. FBA on CICIoT2023 sets standardized feature dimensions 0, 1, and 2 to 3.0, poison ratio 0.2, target class 0 (`fba.yaml`). The manuscript's CIFAR-10 training-stage generator (one-step PGD at 4/255 plus a tanh autoencoder scaled by 4/255) is recorded in `fba.yaml` and is not reimplemented here. The 79.11 / 91.53 pair is the grid-trigger evaluation of `poisoned_resnet18.pth`.
