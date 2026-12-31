#!/usr/bin/env python3
"""Wall time, iterations and peak memory of four production cases.

Every run is its own process on a fixed thread count, and the cases take turns
so that a drift in the machine's state reaches all of them alike. The wall
time is what each deck reports for its solve, without start-up. Run it on an
idle machine: ``python timing.py --threads 1 --output timing_1.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from common import solver_revision

HERE = Path(__file__).resolve().parent

COMMANDS = {
    "IAEA-3D, SANM, 2x2, 10 cm": (
        "assembly_power.py --problem iaea3d --subdivide 2 --dz 10 --kernel sanm"
    ),
    "LMW, 60 s at 0.25 s": "lmw/study.py --dt 0.25",
    "NEACRP A2 boron search": "neacrp/study.py A2",
    "NEACRP A2 ejection, 5 s": "neacrp/study.py A2 --transient --coupling updated",
}
"""Deck command line of every case, relative to this directory."""


def measurements(case: str, record: dict | list) -> tuple[float, int]:
    """Wall time in seconds and iteration count of one deck's record."""
    if case.startswith("IAEA"):
        return record[0]["wall_s"], record[0]["outer_iterations"]
    if case.startswith("LMW"):
        return record["wall_s"], sum(record["iterations"])
    if case.endswith("search"):
        return record["steady_wall_s"], record["picard_iterations"]
    return record["transients"][0]["wall_s"], record["transients"][0]["iterations"]


def run_once(case: str, threads: int) -> dict:
    """Run one case in a fresh process."""
    counts = dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), str(threads)
    )
    script, *options = COMMANDS[case].split()
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "record.json"
        command = [sys.executable, str(HERE / script), *options]
        process = subprocess.Popen(
            [*command, "--output", str(output)],
            env={**os.environ, **counts},
            stdout=subprocess.DEVNULL,
        )
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode:
            raise RuntimeError(f"{case} exited with {process.returncode}")
        wall, iterations = measurements(case, json.loads(output.read_text()))
    return {
        "wall_s": wall,
        "iterations": iterations,
        "peak_memory_MB": usage.ru_maxrss / 1024.0,
        "load_before": os.getloadavg()[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--case", nargs="+", choices=tuple(COMMANDS), default=COMMANDS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runs = {case: [] for case in args.case}
    for _ in range(args.repeats):
        for case, done in runs.items():
            done.append(run_once(case, args.threads))
    record = {
        "threads": args.threads,
        "solver_revision": solver_revision(),
        "processor": platform.processor(),
        "cases": {
            case: {
                "median_wall_s": statistics.median(run["wall_s"] for run in done),
                "runs": done,
            }
            for case, done in runs.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1) + "\n")
    for case, entry in record["cases"].items():
        walls = [run["wall_s"] for run in entry["runs"]]
        last = entry["runs"][-1]
        print(
            f"{case:28s} median {entry['median_wall_s']:8.2f} s "
            f"({min(walls):.2f} to {max(walls):.2f}), "
            f"{last['iterations']} iterations, {last['peak_memory_MB']:.0f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
