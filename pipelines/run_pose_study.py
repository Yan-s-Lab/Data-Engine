#!/usr/bin/env python
"""Run a multi-seed pose study in parallel across GPUs.

Each cell (condition x seed) is a managed pipeline run with its own run directory,
so cells resume independently and completed stages are skipped on re-runs.

    python pipelines/run_pose_study.py --study configs/.../pose_study.yaml
    python pipelines/run_pose_study.py --study ... --only 'A_*,D_*' --seeds 0,1
    python pipelines/run_pose_study.py --study ... --dry-run
    python pipelines/run_pose_study.py --study ... --summarize-only

Scheduling: ``study.devices`` lists GPU ids (or ``cpu``); ``study.jobs_per_device``
cells run on each at once. Each cell sees only its GPU via CUDA_VISIBLE_DEVICES.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config_io import load_config
from common.manifest_io import write_json
from eval.summarize_pose_study import summarize_study
from pipelines.pose_study_plan import Cell, assign_device, expand_study, study_dir_of
from pipelines.run_yaml_pipeline import stage_output_ok

_print_lock = threading.Lock()
_children: set[subprocess.Popen[Any]] = set()


def log(message: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def filter_cells(cells: Sequence[Cell], *, only: str, seeds: str) -> List[Cell]:
    patterns = [p.strip() for p in only.split(",") if p.strip()]
    seed_set = {int(s) for s in seeds.split(",") if s.strip()}
    selected = []
    for cell in cells:
        if patterns and not any(fnmatch.fnmatch(cell.condition, p) for p in patterns):
            continue
        if seed_set and cell.seed not in seed_set:
            continue
        selected.append(cell)
    return selected


def cell_done(cell: Cell) -> bool:
    return all(stage_output_ok(step, cell.run_dir, cell.config) for step in cell.steps)


def write_cell_files(cell: Cell, *, study_name: str, device: str) -> Path:
    pipeline_dir = cell.run_dir / "pipeline"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    config_path = pipeline_dir / "study_config.json"
    write_json(config_path, assign_device(cell.config, device))
    write_json(pipeline_dir / "study_cell.json", cell.metadata(study_name))
    return config_path


def run_cell(cell: Cell, *, slots: "queue.Queue[str]", study_name: str, python_bin: str) -> int:
    device = slots.get()
    try:
        cell_device = "cpu" if device == "cpu" else "0"
        config_path = write_cell_files(cell, study_name=study_name, device=cell_device)
        env = dict(os.environ)
        if device != "cpu":
            env["CUDA_VISIBLE_DEVICES"] = device
        cmd = [
            python_bin,
            str(ROOT / "pipelines" / "run_managed_pipeline.py"),
            "--config", str(config_path),
            "--resume", "true",
            "--python-bin", python_bin,
        ]
        log_path = cell.run_dir / "pipeline" / "study_run.log"
        log(f"start {cell.cell_id} on device {device}")
        started = time.time()
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} device={device}\n")
            log_file.flush()
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            _children.add(proc)
            try:
                returncode = proc.wait()
            finally:
                _children.discard(proc)
        minutes = (time.time() - started) / 60
        status = "done" if returncode == 0 else f"FAILED rc={returncode} (see {log_path})"
        log(f"{status}: {cell.cell_id} in {minutes:.1f} min")
        return returncode
    finally:
        slots.put(device)


def run_cells(cells: Sequence[Cell], *, devices: Sequence[str], jobs_per_device: int,
              study_name: str, python_bin: str) -> List[str]:
    slots: "queue.Queue[str]" = queue.Queue()
    for _ in range(jobs_per_device):
        for device in devices:  # round-robin so cells spread across GPUs first
            slots.put(device)
    failures: List[str] = []
    pending = [c for c in cells if not cell_done(c)]
    log(f"{len(cells) - len(pending)} cells already complete; running {len(pending)} "
        f"on {len(devices)} device(s) x {jobs_per_device} job(s)")
    if not pending:
        return failures
    with ThreadPoolExecutor(max_workers=slots.qsize()) as pool:
        futures = {
            pool.submit(run_cell, cell, slots=slots, study_name=study_name, python_bin=python_bin): cell
            for cell in pending
        }
        finished = 0
        try:
            for future in as_completed(futures):
                finished += 1
                cell = futures[future]
                try:
                    if future.result() != 0:
                        failures.append(cell.cell_id)
                except Exception as exc:  # noqa: BLE001 - report and keep the study going
                    log(f"FAILED: {cell.cell_id}: {exc}")
                    failures.append(cell.cell_id)
                log(f"progress {finished}/{len(pending)}")
        except KeyboardInterrupt:
            log("interrupted; terminating running cells")
            for proc in list(_children):
                proc.terminate()
            for future in futures:
                future.cancel()
            raise
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a multi-seed pose study across GPUs")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--only", default="", help="comma-separated condition name globs")
    parser.add_argument("--seeds", default="", help="comma-separated seeds to run")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="write cell configs and list cells")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    study_cfg = load_config(args.study)
    study = study_cfg.get("study", {})
    study_dir = study_dir_of(study_cfg)
    study_name = study_dir.name
    study_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        print(json.dumps(summarize_study(study_dir), ensure_ascii=False, indent=2))
        return

    cells = filter_cells(expand_study(study_cfg), only=args.only, seeds=args.seeds)
    if not cells:
        raise SystemExit("no cells match --only/--seeds")
    write_json(study_dir / "plan.json", {"study": study_name, "cells": [c.metadata(study_name) for c in cells]})

    if args.dry_run:
        for cell in cells:
            write_cell_files(cell, study_name=study_name, device="0")
            mark = "done" if cell_done(cell) else "todo"
            refs = ",".join(cell.references) or "-"
            print(f"{mark}  {cell.cell_id:48s} steps={','.join(cell.steps)} ref={refs}")
        print(f"{len(cells)} cells; configs under {study_dir}/<cell>/pipeline/study_config.json")
        return

    devices = [str(d) for d in study.get("devices", [0])]
    jobs_per_device = int(study.get("jobs_per_device", 1))
    failures = run_cells(cells, devices=devices, jobs_per_device=jobs_per_device,
                         study_name=study_name, python_bin=args.python_bin)
    summary = summarize_study(study_dir)
    summary["failed_cells"] = failures
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
