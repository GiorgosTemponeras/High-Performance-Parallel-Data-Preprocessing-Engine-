#!/usr/bin/env python3
"""
verify.py
---------
Compares the binary output of scaler_* programs against a reference
produced by scikit-learn's StandardScaler / MinMaxScaler.

Usage:
    python3 verify.py \
        --input  data.bin \
        --output out_standard.bin \
        --N 10000 --D 32 \
        --mode standard

    python3 verify.py \
        --input  data.bin \
        --output out_minmax.bin \
        --N 10000 --D 32 \
        --mode minmax
"""

import argparse
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def load_bin(path: str, N: int, D: int, dtype=np.float64) -> np.ndarray:
    arr = np.fromfile(path, dtype=dtype)
    expected = N * D
    if arr.size != expected:
        raise ValueError(
            f"{path}: expected {expected} elements, got {arr.size}"
        )
    return arr.reshape(N, D)


def main():
    parser = argparse.ArgumentParser(
        description="Verify scaler output against scikit-learn reference."
    )
    parser.add_argument("--input",  required=True, help="Raw binary input file")
    parser.add_argument("--output", required=True, help="Scaler output binary to verify")
    parser.add_argument("--N", type=int, required=True, help="Number of rows")
    parser.add_argument("--D", type=int, required=True, help="Number of columns")
    parser.add_argument("--mode", choices=["standard", "minmax"], required=True)
    parser.add_argument("--dtype", default="float64",
                        choices=["float32", "float64"])
    parser.add_argument("--atol", type=float, default=1e-9,
                        help="Absolute tolerance for pass/fail verdict")
    args = parser.parse_args()

    dt = np.float64 if args.dtype == "float64" else np.float32

    print(f"Loading input  : {args.input}")
    X = load_bin(args.input, args.N, args.D, dtype=dt)

    print(f"Loading output : {args.output}")
    X_out = load_bin(args.output, args.N, args.D, dtype=dt)

    # Reference
    print(f"Computing reference ({args.mode}) …")
    if args.mode == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    X_ref = scaler.fit_transform(X)

    # Compare
    abs_err = np.abs(X_out - X_ref)
    max_err  = abs_err.max()
    mean_err = abs_err.mean()

    print()
    print(f"Max  absolute error : {max_err:.6e}")
    print(f"Mean absolute error : {mean_err:.6e}")

    # Per-column max error (useful for debugging)
    col_max = abs_err.max(axis=0)
    worst_col = col_max.argmax()
    print(f"Worst column        : {worst_col}  (max err = {col_max[worst_col]:.6e})")

    # Verdict
    if max_err <= args.atol:
        print(f"\n✓ PASS  (max_err {max_err:.2e} ≤ atol {args.atol:.2e})")
    else:
        print(f"\n✗ FAIL  (max_err {max_err:.2e} > atol {args.atol:.2e})")
        sys.exit(1)


if __name__ == "__main__":
    main()
