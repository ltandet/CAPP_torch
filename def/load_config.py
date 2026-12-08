from __future__ import annotations

import os
import sys

import yaml


def _config_path(argv):
    if "--config" not in argv:
        return None
    i = argv.index("--config")
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        raise SystemExit("--config needs a YAML path")
    return argv[i + 1]


def apply_config_argv(argv=None, known=None):
    if argv is None:
        argv = sys.argv
    if known is None:
        raise ValueError("known is required: pass the trainer's argparse destinations")
    allowed = set(known)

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
        if key not in allowed:
            skipped.append(key)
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
