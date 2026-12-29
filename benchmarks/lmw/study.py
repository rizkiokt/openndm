#!/usr/bin/env python3
"""LMW with every step converged, holding or updating the coupling.

Run with ``python study.py --dt 0.25 --update --output lmw.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as lmw
from common import benchmark_settings

import openndm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--subdivide", type=int, default=1)
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    geometry, library, rods = lmw.build(args.subdivide)
    model = openndm.Model(geometry, library, benchmark_settings(kernel="sanm"))
    iterations: list[int] = []
    clock = time.perf_counter()
    k_eff, history = lmw.run(
        model,
        rods,
        dt=args.dt,
        update_coupling=args.update,
        iterations=iterations,
    )
    peak = max(history.tolist(), key=lambda row: row[1])
    record = {
        "dt": args.dt,
        "subdivide": args.subdivide,
        "updated_coupling": args.update,
        "k_eff": k_eff,
        "peak_time_s": peak[0],
        "peak_power": peak[1],
        "end_power": history[-1, 1],
        "iterations": iterations,
        "wall_s": time.perf_counter() - clock,
        "history": history.tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1) + "\n")
    print(
        f"LMW dt={args.dt} sub={args.subdivide} updated={args.update}: "
        f"k {k_eff:.6f}, peak {peak[1]:.5f} at {peak[0]:.3f} s, "
        f"60 s {history[-1, 1]:.5f}, {sum(iterations)} iterations, "
        f"{record['wall_s']:.0f} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
