"""Turn a manuscript YAML config into existing CLI flags.

Only keys under `cli` are inserted, and only when that flag is already defined
on the trainer. Keys under `record` are printed and not passed. An explicit
flag on the command line is left as written.
"""
from __future__ import annotations

import os
import sys

import yaml

# Flags parse_args already defines. Nothing else is invented.
_FLAGS = {
    "device",
    "poisoned_ckpt",
    "defense_mode",
    "clean_data_ratio",
    "plug_epochs",
    "fed_local_epochs",
    "plug_lr",
    "fed_plug_lr",
    "plug_optimizer",
    "batch_size",
    "num_workers",
    "ba_target_label",
    "asr_eval_attack",
    "save_combined",
    "tpgd_eps",
    "tpgd_steps",
    "loss_w_acc",
    "loss_w_ra",
    "loss_w_bce",
    "loss_w_asr",
    "asr_scale",
    "snpd_adv_target_mode",
    "fed_rounds",
    "num_clients",
    "dirichlet_alpha",
    "fed_agg",
    "fedavg_plug_mix",
    "num_trusted_clients",
    "clean_client_select",
    "min_class_frac",
    "reselect_every",
    "fed_eval_test_interval",
    "random_seed",
    "run_tag",
    "fed_metrics_csv",
    "eval_ckpt",
}
_STORE_TRUE = {"reload_best_for_final"}


def _config_path(argv):
    if "--config" not in argv:
        return None
    i = argv.index("--config")
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        raise SystemExit("--config needs a YAML path")
    return argv[i + 1]


def apply_config_argv(argv=None):
    if argv is None:
        argv = sys.argv
    path = _config_path(argv)
    if not path:
        return argv
    if not os.path.isfile(path):
        raise SystemExit(f"Config not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    cli = data.get("cli") or {}
    record = data.get("record") or {}
    present = set(argv)
    extra = []
    skipped = []
    for key, val in cli.items():
        flag = "--" + str(key).replace("-", "_")
        if flag in present:
            continue
        if key not in _FLAGS and key not in _STORE_TRUE:
            skipped.append(key)
            continue
        if key in _STORE_TRUE:
            if val:
                extra.append(flag)
            continue
        if val is None or val is False:
            continue
        extra.extend([flag, str(val)])
    if extra:
        argv[:] = [argv[0], *extra, *argv[1:]]
    print(f"config: {path}")
    if extra:
        print("config flags:", " ".join(extra))
    if skipped:
        print("config cli keys with no trainer flag:", ", ".join(skipped))
    if record:
        print("config record (not passed to the trainer):")
        for key, val in record.items():
            print(f"  {key}: {val}")
    return argv
