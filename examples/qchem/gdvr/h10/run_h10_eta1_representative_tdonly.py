#!/usr/bin/env python3
"""Run H10 representative TDVP-only CAP jobs with eta=1 and save-every-step output."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
RUN_ROOT = SCRIPT_PATH.parent
DRIVER = RUN_ROOT / "h10_bg_tdvp_cap.py"
BENCHMARK_ROOT = Path(os.environ.get("GDVR_RESULTS", RUN_ROOT / "benchmark_results"))

GEOMETRIES = ("afm", "bonding", "edge_localized")
INTENSITIES = ("off", "I1e13", "I5e14")
AMPLITUDES = {
    "off": 0.0,
    "I1e13": 0.016880323915389028,
    "I5e14": 0.11936191509197033,
}

LZ = 18.0
NZ = int(os.environ.get("GDVR_NZ", "64"))
BOND_DIM = int(os.environ.get("GDVR_D", "40"))
NEWTON_CYCLES = 200
DT = 0.1
OMEGA = 0.05841455452769231
CYCLES = 2.0
SAVE_EVERY = 1
CAP_WIDTH = 3.5
CAP_STRENGTH = 1.0
CAP_ORDER = 2


def eta_label(eta: float) -> str:
    return f"{eta:g}".replace(".", "p")


def cases() -> list[tuple[str, str]]:
    return [(geometry, intensity) for geometry in GEOMETRIES for intensity in INTENSITIES]


def output_dir_for_case(geometry: str, intensity: str) -> Path:
    return (
        BENCHMARK_ROOT
        / f"h10_{geometry}_bg_tdvp_cap_Nz{NZ}_D{BOND_DIM}_{intensity}_eta{eta_label(CAP_STRENGTH)}_save1"
    )


def has_tdvp_output(output_dir: Path) -> bool:
    """Return true if the directory contains real TDVP output/resume data."""
    marker_files = (
        "td_timeseries_latest.npz",
        "progress_latest.json",
        "summary.json",
        "latest_state.pkl",
        "final_state.pkl",
    )
    if any((output_dir / name).exists() for name in marker_files):
        return True

    checkpoints = output_dir / "checkpoints"
    if checkpoints.is_dir():
        if any(checkpoints.glob("step_*.npz")):
            return True
        if any(checkpoints.glob("state_step_*.pkl")):
            return True

    return False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task-index", type=int, help="Run one case from the built-in nine-case list.")
    group.add_argument("--all", action="store_true", help="Run all nine cases sequentially.")
    group.add_argument("--list", action="store_true", help="List built-in cases and exit.")
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Allow h10_bg_tdvp_cap.py to resume an existing output directory.",
    )
    parser.add_argument("--python", default=sys.executable, help="Python executable for the TDVP driver.")
    return parser.parse_args(argv)


def selected_cases(args) -> list[tuple[str, str]]:
    all_cases = cases()
    if args.list:
        for idx, (geometry, intensity) in enumerate(all_cases):
            print(
                f"{idx}: geometry={geometry} intensity={intensity} "
                f"amplitude={AMPLITUDES[intensity]:.16g} output={output_dir_for_case(geometry, intensity)}"
            )
        return []
    if args.all:
        return all_cases
    if args.task_index < 0 or args.task_index >= len(all_cases):
        raise SystemExit(f"--task-index must be in [0, {len(all_cases) - 1}], got {args.task_index}")
    return [all_cases[args.task_index]]


def run_case(geometry: str, intensity: str, *, python: str, resume_existing: bool) -> int:
    output_dir = output_dir_for_case(geometry, intensity)
    if output_dir.exists() and not resume_existing:
        if has_tdvp_output(output_dir):
            print(
                f"[H10 eta=1 representative TD-only] refusing to reuse existing TDVP output directory: {output_dir}\n"
                "Pass --resume-existing if you intentionally want the TDVP driver to resume it.",
                flush=True,
            )
            return 3
        print(
            f"[H10 eta=1 representative TD-only] reusing empty/stale output directory with no TDVP data: {output_dir}",
            flush=True,
        )

    amplitude = AMPLITUDES[intensity]
    cmd = [
        python,
        str(DRIVER),
        "--geometry",
        geometry,
        "--intensity",
        intensity,
        "--nz",
        str(NZ),
        "--bond-dim",
        str(BOND_DIM),
        "--newton-cycles",
        str(NEWTON_CYCLES),
        "--dt",
        f"{DT:.16g}",
        "--omega",
        f"{OMEGA:.16g}",
        "--cycles",
        f"{CYCLES:.16g}",
        "--drive-amplitude",
        f"{amplitude:.16g}",
        "--save-every",
        str(SAVE_EVERY),
        "--cap-width",
        f"{CAP_WIDTH:.16g}",
        "--cap-strength",
        f"{CAP_STRENGTH:.16g}",
        "--cap-order",
        str(CAP_ORDER),
        "--require-dmrg-cache",
        "--output-dir",
        str(output_dir),
    ]

    print("=" * 72, flush=True)
    print("[H10 eta=1 representative TD-only] CAP run", flush=True)
    print(f"geometry         : {geometry}", flush=True)
    print(f"intensity        : {intensity}", flush=True)
    print(f"drive amplitude  : {amplitude:.16g}", flush=True)
    print(f"grid             : Lz={LZ:.1f}, Nz={NZ}", flush=True)
    print(f"TD               : dt={DT:.16g}, save_every={SAVE_EVERY}, D={BOND_DIM}", flush=True)
    print(f"CAP              : width={CAP_WIDTH:.16g}, eta={CAP_STRENGTH:.16g}, order={CAP_ORDER}", flush=True)
    print("DMRG cache       : required; static DMRG will not be recomputed", flush=True)
    print(f"output directory : {output_dir}", flush=True)
    print("=" * 72, flush=True)
    return subprocess.run(cmd, check=False).returncode


def main(argv=None) -> int:
    args = parse_args(argv)
    if not DRIVER.exists():
        raise SystemExit(f"TDVP driver not found: {DRIVER}")

    status = 0
    for geometry, intensity in selected_cases(args):
        status = run_case(geometry, intensity, python=args.python, resume_existing=args.resume_existing)
        if status != 0:
            return status
    return status


if __name__ == "__main__":
    raise SystemExit(main())
