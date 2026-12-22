#!/usr/bin/env python3
"""
benchmark.py
------------
Runs all scaler implementations across multiple dataset sizes and thread counts,
collects timing output, and prints a summary table.

Usage:
    python3 benchmark.py [--quick]

Assumes all binaries are already built (see Makefile).
Set --quick to run only the Small dataset for a fast smoke-test.
"""

import argparse
import subprocess
import re
import sys
import os
import time

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

SIZES = [
    # label    N           D
    ("Small",  1_000_000,  32),
    ("Medium", 5_000_000,  64),
    ("Large",  10_000_000, 128),
]

OMP_THREADS  = [1, 2, 4, 8, 16]
MPI_PROCS    = [1, 2, 4, 8]
MODES        = ["standard", "minmax"]
BLOCK_ROWS   = 100_000

BIN_DIR      = os.path.dirname(os.path.abspath(__file__))

BINARIES = {
    "serial": os.path.join(BIN_DIR, "serial", "scaler_serial"),
    "simd"  : os.path.join(BIN_DIR, "simd",   "scaler_simd"),
    "omp"   : os.path.join(BIN_DIR, "omp",    "scaler_omp"),
    "mpi"   : os.path.join(BIN_DIR, "mpi",    "scaler_mpi"),
}

DATA_DIR = "/tmp/scaler_bench"


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def run(cmd, env=None, timeout=600):
    """Run a shell command; return (stdout, stderr, elapsed_sec)."""
    t0 = time.monotonic()
    result = subprocess.run(
        cmd, shell=True,
        capture_output=True, text=True,
        env=env, timeout=timeout
    )
    elapsed = time.monotonic() - t0
    return result.stdout, result.stderr, elapsed


def extract_time(output: str, key: str) -> float:
    """Extract a float from lines like 'Total time      : 3.142 s'."""
    pattern = re.compile(rf"{re.escape(key)}\s*:\s*([\d.]+)\s*s", re.IGNORECASE)
    m = pattern.search(output)
    return float(m.group(1)) if m else float("nan")


def generate_data(path, N, D, label):
    if os.path.exists(path):
        print(f"  [cache] {label} data exists: {path}")
        return
    print(f"  Generating {label} data ({N}×{D}) …", flush=True)
    cmd = (f"python3 {BIN_DIR}/generate_data.py "
           f"--samples {N} --features {D} "
           f"--output {path} --dtype float64")
    stdout, stderr, _ = run(cmd, timeout=300)
    if not os.path.exists(path):
        print(f"  ERROR generating data:\n{stderr}", file=sys.stderr)
        sys.exit(1)
    print(f"  Done: {os.path.getsize(path)/1e9:.2f} GB")


# -----------------------------------------------------------------------
# Benchmark runners
# -----------------------------------------------------------------------

def bench_serial(label, inp, N, D, mode):
    out = f"{DATA_DIR}/out_{label}_serial_{mode}.bin"
    cmd = (f"{BINARIES['serial']} {inp} {out} {N} {D} {mode} {BLOCK_ROWS}")
    stdout, stderr, wall = run(cmd)
    total = extract_time(stdout, "Total time")
    return total


def bench_simd(label, inp, N, D, mode):
    out = f"{DATA_DIR}/out_{label}_simd_{mode}.bin"
    cmd = (f"{BINARIES['simd']} {inp} {out} {N} {D} {mode} {BLOCK_ROWS}")
    stdout, stderr, wall = run(cmd)
    return extract_time(stdout, "Total time")


def bench_omp(label, inp, N, D, mode, nthreads):
    import os as _os
    out = f"{DATA_DIR}/out_{label}_omp{nthreads}_{mode}.bin"
    env = dict(_os.environ)
    env["OMP_NUM_THREADS"] = str(nthreads)
    cmd = (f"{BINARIES['omp']} {inp} {out} {N} {D} {mode} {BLOCK_ROWS}")
    stdout, stderr, wall = run(cmd, env=env)
    return extract_time(stdout, "Total time")


def bench_mpi(label, inp, N, D, mode, nprocs):
    out = f"{DATA_DIR}/out_{label}_mpi{nprocs}_{mode}.bin"
    mpirun = "mpirun"
    cmd = (f"{mpirun} -n {nprocs} {BINARIES['mpi']} "
           f"{inp} {out} {N} {D} {mode} {BLOCK_ROWS}")
    stdout, stderr, wall = run(cmd)
    return extract_time(stdout, "Total time")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Run only the Small dataset")
    parser.add_argument("--mode", default="standard",
                        choices=["standard", "minmax"])
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    sizes = SIZES[:1] if args.quick else SIZES
    mode  = args.mode

    # ---- header ----
    print()
    print("=" * 70)
    print(f"  BENCHMARK  mode={mode}  block_rows={BLOCK_ROWS}")
    print("=" * 70)

    results = []   # list of dicts for summary

    for label, N, D in sizes:
        inp = f"{DATA_DIR}/data_{label}.bin"
        generate_data(inp, N, D, label)

        file_gb = N * D * 8 / 1e9
        print(f"\n{'─'*70}")
        print(f"  Dataset: {label}  N={N:,}  D={D}  "
              f"file={file_gb:.2f} GB  mode={mode}")
        print(f"{'─'*70}")

        row = {"label": label, "N": N, "D": D, "file_gb": file_gb}

        # Serial
        if os.path.exists(BINARIES["serial"]):
            t = bench_serial(label, inp, N, D, mode)
            row["serial"] = t
            print(f"  Serial          : {t:.3f} s")
        else:
            row["serial"] = float("nan")
            print("  Serial          : (binary not found)")

        # SIMD
        if os.path.exists(BINARIES["simd"]):
            t = bench_simd(label, inp, N, D, mode)
            row["simd"] = t
            speedup = row["serial"] / t if t > 0 else float("nan")
            print(f"  SIMD            : {t:.3f} s  (speedup {speedup:.2f}×)")
        else:
            print("  SIMD            : (binary not found)")

        # OpenMP
        row["omp"] = {}
        if os.path.exists(BINARIES["omp"]):
            for nt in OMP_THREADS:
                t = bench_omp(label, inp, N, D, mode, nt)
                row["omp"][nt] = t
                speedup = row["serial"] / t if t > 0 else float("nan")
                print(f"  OMP threads={nt:<3}: {t:.3f} s  (speedup {speedup:.2f}×)")
        else:
            print("  OMP             : (binary not found)")

        # MPI
        row["mpi"] = {}
        if os.path.exists(BINARIES["mpi"]):
            for np_ in MPI_PROCS:
                t = bench_mpi(label, inp, N, D, mode, np_)
                row["mpi"][np_] = t
                speedup = row["serial"] / t if t > 0 else float("nan")
                print(f"  MPI nprocs={np_:<3} : {t:.3f} s  (speedup {speedup:.2f}×)")
        else:
            print("  MPI             : (binary not found)")

        results.append(row)

    # ---- summary table ----
    print()
    print("=" * 70)
    print("  SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Dataset':<10} {'Size (GB)':>10} {'Serial':>10} "
          f"{'SIMD':>10} {'OMP-8':>10} {'MPI-4':>10}")
    print("-" * 70)
    for r in results:
        serial = r.get("serial", float("nan"))
        simd   = r.get("simd",   float("nan"))
        omp8   = r.get("omp",{}).get(8, float("nan"))
        mpi4   = r.get("mpi",{}).get(4, float("nan"))
        print(f"{r['label']:<10} {r['file_gb']:>10.2f} "
              f"{serial:>10.3f} {simd:>10.3f} {omp8:>10.3f} {mpi4:>10.3f}")

    print()


if __name__ == "__main__":
    main()
