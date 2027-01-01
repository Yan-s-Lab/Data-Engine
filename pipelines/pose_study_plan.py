"""Expand a pose study config into per-cell managed-pipeline configs.

A study is ``conditions x seeds``; a condition may also carry a ``matrix`` of variables
that expands into one condition per combination. Every string in the merged config may
use ``{placeholders}``: study ``vars``, matrix variables, ``seed``, ``condition``,
``cell_id``, ``run_dir`` and ``study_dir``. A string that is exactly one placeholder
keeps the variable's type (``"{real_count}"`` -> 300).

    study:
      name: pose_revision
      artifacts_root: artifacts/runs/yk003/pose_study
      seeds: [0, 1, 2]
      reference_condition: A_real
      vars: {holdout: ..., anchor: ...}
      defaults: {build_mixed: {...}, train_yolo: {...}, eval_yolo: {...}, pipeline: {...}}
    conditions:
      - name: A_real
      - name: grid_r{real_count}_x{synth_count}
        matrix: {real_count: [300, 1351], synth_count: [0, 479]}
        reference: grid_r{real_count}_x0      # or a list: [A_os, S_random]
        build_mixed: {real_count: "{real_count}", synth_count: "{synth_count}"}
"""
from __future__ import annotations

import copy
import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

RESERVED_CONDITION_KEYS = {"name", "matrix", "seeds", "reference", "description"}
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_UNSAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class Cell:
    cell_id: str
    condition: str
    seed: int
    references: List[str]
    variables: Dict[str, Any]
    config: Dict[str, Any]
    run_dir: Path
    steps: List[str] = field(default_factory=list)

    def metadata(self, study_name: str) -> Dict[str, Any]:
        return {
            "study": study_name,
            "cell_id": self.cell_id,
            "condition": self.condition,
            "seed": self.seed,
            "references": self.references,
            "variables": self.variables,
            "steps": self.steps,
        }


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge mappings; non-mapping values (including lists) are replaced."""
    merged: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def render(value: Any, variables: Mapping[str, Any]) -> Any:
    """Substitute {placeholders}; unknown placeholders are left untouched."""
    if isinstance(value, str):
        whole = _PLACEHOLDER.fullmatch(value)
        if whole and whole.group(1) in variables:
            return variables[whole.group(1)]
        return _PLACEHOLDER.sub(
            lambda m: str(variables[m.group(1)]) if m.group(1) in variables else m.group(0),
            value,
        )
    if isinstance(value, Mapping):
        return {k: render(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [render(v, variables) for v in value]
    return value


def safe_id(text: str) -> str:
    return _UNSAFE_ID_CHARS.sub("_", text).strip("_")


def expand_matrix(matrix: Mapping[str, Sequence[Any]] | None) -> List[Dict[str, Any]]:
    if not matrix:
        return [{}]
    keys = list(matrix)
    for key in keys:
        if not isinstance(matrix[key], list) or not matrix[key]:
            raise ValueError(f"matrix.{key} must be a non-empty list")
    return [dict(zip(keys, combo)) for combo in itertools.product(*(matrix[k] for k in keys))]


def resolve_references(raw: Any, variables: Mapping[str, Any], condition: str) -> List[str]:
    """Normalize a condition's reference(s) to a list, dropping self-references."""
    if raw is None:
        return []
    items = raw if isinstance(raw, list) else [raw]
    refs = [safe_id(str(render(str(item), variables))) for item in items if item]
    return [r for r in refs if r != condition]


def study_dir_of(study_cfg: Mapping[str, Any]) -> Path:
    study = study_cfg.get("study", {})
    name = safe_id(str(study.get("name", "")).strip())
    if not name:
        raise ValueError("study.name is required")
    return Path(str(study.get("artifacts_root", "artifacts/runs/pose_study"))) / name


def expand_study(study_cfg: Mapping[str, Any]) -> List[Cell]:
    study = study_cfg.get("study", {})
    conditions = study_cfg.get("conditions", [])
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("conditions must be a non-empty list")

    study_dir = study_dir_of(study_cfg)
    study_vars = dict(study.get("vars", {}) or {})
    defaults = dict(study.get("defaults", {}) or {})
    default_seeds = list(study.get("seeds", [0]))
    default_reference = study.get("reference_condition")

    cells: List[Cell] = []
    seen_ids: set[str] = set()
    for condition in conditions:
        if not isinstance(condition, Mapping) or not str(condition.get("name", "")).strip():
            raise ValueError("every condition needs a name")
        overrides = {k: v for k, v in condition.items() if k not in RESERVED_CONDITION_KEYS}
        for matrix_vars in expand_matrix(condition.get("matrix")):
            base_vars = {**study_vars, **matrix_vars}
            name = safe_id(str(render(str(condition["name"]), base_vars)))
            references = resolve_references(condition.get("reference", default_reference), base_vars, name)
            for seed in condition.get("seeds", default_seeds):
                cell_id = f"{name}__s{int(seed)}"
                if cell_id in seen_ids:
                    raise ValueError(f"duplicate cell id: {cell_id}")
                seen_ids.add(cell_id)
                run_dir = study_dir / cell_id
                variables = {
                    **base_vars,
                    "seed": int(seed),
                    "condition": name,
                    "cell_id": cell_id,
                    "run_dir": str(run_dir),
                    "study_dir": str(study_dir),
                }
                config = render(deep_merge(defaults, overrides), variables)
                config["run"] = {"run_id": cell_id, "artifacts_root": str(study_dir)}
                pipeline = dict(config.get("pipeline", {}) or {})
                steps = list(pipeline.get("steps", []))
                if not steps:
                    raise ValueError(f"condition {name} has no pipeline.steps")
                pipeline.setdefault("resume_from_artifacts", True)
                config["pipeline"] = pipeline
                cells.append(
                    Cell(
                        cell_id=cell_id,
                        condition=name,
                        seed=int(seed),
                        references=references,
                        variables=matrix_vars,
                        config=config,
                        run_dir=run_dir,
                        steps=steps,
                    )
                )
    # Interleave seeds so the first seed of every condition finishes first.
    order = {c.condition: i for i, c in enumerate(cells)}
    return sorted(cells, key=lambda c: (c.seed, order[c.condition]))


def assign_device(config: Mapping[str, Any], device: str) -> Dict[str, Any]:
    """Set the device for GPU stages; the runner masks GPUs with CUDA_VISIBLE_DEVICES."""
    updated = copy.deepcopy(dict(config))
    for section in ("train_yolo", "eval_yolo", "annotation"):
        if isinstance(updated.get(section), Mapping):
            updated[section] = {**updated[section], "device": device}
    return updated
