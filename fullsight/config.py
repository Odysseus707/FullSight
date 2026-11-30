"""Load and save config.json, the single place for every threshold and parameter.

config.json can hold per-device overrides under "profiles". The "jetson" profile is applied automatically
on a Jetson; main.py --profile picks one explicitly (or "none").
"""
import copy
import json
import os
from collections import OrderedDict

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
JETSON_MARKER = "/etc/nv_tegra_release"


def load(path=CONFIG_PATH):
    """The raw file contents, including the profiles section. Use effective() to get the settings to run with."""
    with open(path) as f:
        return json.load(f, object_pairs_hook=OrderedDict)


def save(cfg, path=CONFIG_PATH):
    # write to a temp file first so a crash can't leave a half-written config
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def detect_profile():
    return "jetson" if os.path.exists(JETSON_MARKER) else None


def effective(raw, profile):
    """Settings with the profile's overrides merged on top. profile=None means no overrides."""
    cfg = copy.deepcopy(raw)
    profiles = cfg.pop("profiles", {})
    if profile is None:
        return cfg
    if profile not in profiles or profile.startswith("_"):
        names = [name for name in profiles if not name.startswith("_")]
        raise SystemExit("Unknown profile %r. config.json has: %s" % (profile, ", ".join(names) or "none"))
    _merge(cfg, profiles[profile])
    return cfg


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
