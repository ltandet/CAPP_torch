# CAPP

Coverage-aware client selection and plug-in repair, from `train_snpd_plug_and_eval.py`. Baselines (Plug-in-FT, Plug-in-AT, NP-FL, AdaBoB, DiffGM) and ablation drivers are not included. `plug_optimizer.py` builds SGD and Adam only.

The saved model is the plug after round `R`. `--reload_best_for_final` still exists and is off unless you pass it. Presets no longer turn it on. Passing it reloads the lowest test-ASR plug before the final save, which is not the reported protocol.

The manuscript values, and every place they disagree with this trainer, are in `configs/cifar10_main.yaml` and `configs/README.md`. `main_cifar.yaml` points there. `--config` copies the `cli:` map onto existing flags and does not change the training math. Do not add `--paper_main_experiment` or `--snpd_low_asr`; those flags overwrite the loss weights and the TPGD budget after the file is read. The code's TPGD step is `0.2 * eps` (about 1.6/255). The manuscript writes 2/255, and this script has no separate step-size argument.

Historical `fed_main_v2_r60` logs have `reload_best_for_final=1`. Those saved files are the test min-ASR reloads. A run of the command below writes the round-60 model instead. The per-round CSV from those old logs records rounds, local epochs, alpha, and seed. It does not record the learning rate or the loss weights.

Run from the package root, with CIFAR-10 available as `./data` (the training script's own path) and the contaminated ResNet at the `--poisoned_ckpt` path. Repeat for alpha in {0.1, 0.3, 0.5} and seed in {2024, 2025, 2026}.

```
python def/train_snpd_plug_and_eval.py --config configs/cifar10_main.yaml --poisoned_ckpt <poisoned_resnet18.pth> --num_workers 0 --device 0 --run_tag main_r60_a0.1_s2024 --fed_metrics_csv logs/main_r60_a0.1_s2024.csv --save_combined checkpoints/main_r60_a0.1_s2024.pth
```

Change `dirichlet_alpha` and `random_seed` in the YAML, or pass those two flags after `--config`, for the other eight runs. A flag on the command line overrides the file.

Files: `train_snpd_plug_and_eval.py`, `load_config.py`, `s_npd.py`, `def_client.py`, `plug_optimizer.py`, `trigger.py`, `dba.py`, `resnet_cifar.py`, `resnet_stem.py`.
