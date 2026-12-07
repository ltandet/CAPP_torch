# Manuscript configs

Values are taken from `CAPP_clean_manuscript_omegaR.tex` (§5.1, the default CIFAR-10 table, and the GTSRB, CICIoT2023, DBA, BadNets, and availability tables). `def/load_config.py` copies the `cli:` map onto existing trainer flags. `record:` is printed and not passed. An explicit command-line flag overrides the file.

```
python def/train_snpd_plug_and_eval.py --config configs/cifar10_main.yaml --device 0
```

Repeat that file's `sweep` for the other alphas and seeds. Do not add `--paper_main_experiment` or `--snpd_low_asr`; those overwrite the loss weights and the TPGD budget after the config is read.

| File | What it is |
| --- | --- |
| `cifar10_main.yaml` | Main CIFAR-10 FBA repair, final-round model |
| `gtsrb.yaml` | GTSRB FBA |
| `ciciot2023.yaml` | CICIoT2023 FBA |
| `attacks/fba.yaml` | FBA construction in §5.1 |
| `attacks/dba.yaml` | DBA construction and the R=80, E=3 repair row |
| `attacks/badnets.yaml` | BadNets diagnostic budget, R=72, E=1 |
| `availability_table14.yaml` | Same 50 of 100 clients online every round |

The trainer is the CIFAR-10 ResNet18 script. GTSRB and CICIoT2023 configs still parse. They do not switch the dataset.

## MISMATCH

The config keeps the manuscript number. The trainer is unchanged.

1. TPGD step on images is 2/255 (ε/4). The trainer sets the step to `0.2 * tpgd_eps` (ε/5, about 1.6/255). There is no step flag. Same item on the DBA repair row and on GTSRB.
2. CICIoT2023 step is 0.0875 (ε/4). `0.2 * 0.35` is 0.07.
3. Purification loss, in the order the weights are passed. L_cons is CE(F(x_pert), y). The trainer's second term is CE on the perturbed sample toward the clean argmax. L_err is -log(1 - p_y_proxy(F(x)) + ε0) on the clean forward. The trainer's third term uses perturbed probabilities and the top class of those perturbed logits. L_proxy is the same suppression of y_proxy on the perturbed forward. The trainer's fourth term suppresses the clean argmax on the perturbed probabilities.
4. The log in those two suppression terms is -log(1 - p + ε0). The trainer uses -log(1.0001 - p + 1e-12).
5. The trainer then divides the four terms by `(1, 5, 5, asr_scale)`. The manuscript has no such scales. `asr_scale` defaults to 10 and is not set by these files.
6. ρ = 0.05 is passed as `--min_class_frac`. The trainer describes the default greedy rule as scale-invariant in ρ unless `--coverage_cap1`. The manuscript's ρ saturates a class once its coverage reaches ρ. The config does not pass `--coverage_cap1`.
7. The manuscript names the repair seed argument `--seed`. The trainer flag is `--random_seed`.
8. DBA ASR in `evaluate_dba_asr` drops test images whose label is already the target. §5.1 does not say that.
9. §5.1 FBA is a full-image one-step PGD residual plus an autoencoder term, not a patch. `checkpoints/verify_model.py` and the trainer's default ASR use a left-top 3×3 grid. The reported 79.11 / 91.53 pair is that grid evaluation.
10. `--reselect_every` drops the previous client window. Table 14's dynamic rule reruns coverage on the same 50 online clients and does not drop them. The availability file does not pass `--reselect_every`.
11. This trainer's `NUM_CLASSES` is 10 and its data loader is CIFAR-10. It does not build the GTSRB head (43 classes) or ResNet1d-18.
12. `fed_eval_test_interval` defaults to 1, which prints the test set after every round. The CIFAR-10 file sets it to 0: the test set measures the finished run and does not select the saved weights. `--reload_best_for_final` is not passed.

## NOT STATED

Left null in `record`. Not filled from the CIFAR-10 table.

1. Main CIFAR-10 experiment: no per-round online subset. The fixed selected set is kept. Fifty online clients are Table 14 only.
2. GTSRB: federated rounds, local epochs, batch size, Ks, ρ, and the four loss weights.
3. CICIoT2023: rounds, local epochs, Ks, and ρ. The clip `[-5, 5]` is stated in the text and has no flag.
4. Table 14: the round budget and the seed list. The three policies are described in `record` because no flag matches them.
5. BadNets table: patch geometry, poison ratio, learning rate, batch size, loss weights, and TPGD. The contaminated pair 74.57 / 97.02 and the budget R=72, E=1, N=100, Ks=10, α=0.1 are stated.
6. ε0 in the loss is only "a positive constant". No manuscript value is entered. The numeric stand-in used by the trainer is listed under MISMATCH.

Momentum 0 and weight decay 0 are stated and match the hardcoded SGD constructor. They have no flags.
