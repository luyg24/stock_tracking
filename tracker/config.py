"""Config loading (PRD 附录 B.1: all thresholds live in config.yaml)."""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


def _merge(base: dict, over: dict) -> dict:
    """Recursive dict merge: `over` wins on scalar conflicts (PRD 附录 B.1)."""
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    # Optional local override (secrets / machine-specific values, gitignored).
    local = os.path.join(os.path.dirname(path), "config.local.yaml")
    if os.path.exists(local):
        with open(local, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return cfg


CFG = load_config()

# Standard storage locations (root = project dir)
DATA_DIR = os.path.join(ROOT, "data")
LEDGER_DIR = os.path.join(ROOT, "ledger")
RAW_DIR = os.path.join(ROOT, "data_raw")

for _d in (DATA_DIR, LEDGER_DIR, RAW_DIR):
    os.makedirs(_d, exist_ok=True)
