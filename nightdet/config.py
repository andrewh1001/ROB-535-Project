"""Config loading: config.yaml + dotted command-line overrides (--set a.b=c)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


def _parse_value(s: str):
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def set_dotted(cfg: dict, key: str, value) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must look like key.sub=value, got {ov!r}")
        k, v = ov.split("=", 1)
        set_dotted(cfg, k.strip(), _parse_value(v.strip()))
    cfg["_config_path"] = str(path)
    return cfg


def p(cfg: dict, key: str) -> Path:
    """Path from cfg['paths'][key]. A relative path is taken relative to the config file's folder."""
    q = Path(str(cfg["paths"][key]))
    if not q.is_absolute() and cfg.get("_config_path"):
        q = (Path(cfg["_config_path"]).resolve().parent / q).resolve()
    return q


def dump(cfg: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2, default=str))


def deep(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
