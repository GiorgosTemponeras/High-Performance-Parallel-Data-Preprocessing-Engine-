#!/bin/bash
# =============================================================================
# run_correctness.sh
#
# Usage:
#   bash run_correctness.sh /scratch/hpcgrp25
# =============================================================================

set -euo pipefail

SCRATCH="${1:-/scratch/hpcgrp25}"
SCALER_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="${SCALER_DIR}/results/correctness.log"

mkdir -p "${SCALER_DIR}/results"

SERIAL="${SCALER_DIR}/serial/scaler_serial"
SIMD="${SCALER_DIR}/simd/scaler_simd"
OMP="${SCALER_DIR}/omp/scaler_omp"
MPI="${SCALER_DIR}/mpi/scaler_mpi"
CUDA="${SCALER_DIR}/cuda/scaler_cuda"

PASS=0
FAIL=0

# ── Small dataset for correctness (fast) ─────────────────────────────────────
N=50000
D=32
BIN="/tmp/correctness_test.bin"
MODES=(standard minmax)

echo "============================================================" | tee "${LOG}"
echo "  Correctness Check — $(date)" | tee -a "${LOG}"
echo "  N=${N}  D=${D}" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"

# Generate test data if needed
if [[ ! -f "${BIN}" ]]; then
    echo "Generating test dataset..." | tee -a "${LOG}"
    python3 "${SCALER_DIR}/generate_data.py" \
        --samples "${N}" --features "${D}" \
        --output "${BIN}" --dtype float64 >> "${LOG}" 2>&1
fi

# ── Check function ────────────────────────────────────────────────────────────
check() {
    local name="$1" outfile="$2" mode="$3"
    echo -n "  ${name} (${mode}) ... " | tee -a "${LOG}"
    local result
    result=$(python3 "${SCALER_DIR}/verify.py" \
        --input "${BIN}" --output "${outfile}" \
        --N "${N}" --D "${D}" --mode "${mode}" 2>&1)
    if echo "${result}" | grep -q "PASS"; then
        local max_err
        max_err=$(echo "${result}" | grep "Max" | grep -oP '[\d.e+-]+' | head -1)
        echo "PASS  (max_err=${max_err})" | tee -a "${LOG}"
        PASS=$((PASS + 1))
    else
        echo "FAIL" | tee -a "${LOG}"
        echo "${result}" >> "${LOG}"
        FAIL=$((FAIL + 1))
    fi
}

# ── Run each implementation ───────────────────────────────────────────────────
for mode in "${MODES[@]}"; do
    echo "" | tee -a "${LOG}"
    echo "── mode: ${mode} ────────────────────────────────────────────" | tee -a "${LOG}"

    # Serial
    if [[ -x "${SERIAL}" ]]; then
        OUT="/tmp/out_serial_${mode}.bin"
        "${SERIAL}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" > /dev/null 2>&1
        check "serial" "${OUT}" "${mode}"
    else
        echo "  serial: SKIP (not built)" | tee -a "${LOG}"
    fi

    # SIMD
    if [[ -x "${SIMD}" ]]; then
        OUT="/tmp/out_simd_${mode}.bin"
        "${SIMD}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" > /dev/null 2>&1
        check "simd  " "${OUT}" "${mode}"
    else
        echo "  simd: SKIP (not built)" | tee -a "${LOG}"
    fi

    # OMP
    if [[ -x "${OMP}" ]]; then
        for nt in 1 4 8; do
            OUT="/tmp/out_omp${nt}_${mode}.bin"
            OMP_NUM_THREADS="${nt}" "${OMP}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" > /dev/null 2>&1
            check "omp-${nt} " "${OUT}" "${mode}"
        done
    else
        echo "  omp: SKIP (not built)" | tee -a "${LOG}"
    fi

    # MPI
    if [[ -x "${MPI}" ]]; then
        for np in 1 4 8; do
            OUT="/tmp/out_mpi${np}_${mode}.bin"
            mpirun -n "${np}" "${MPI}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" > /dev/null 2>&1
            check "mpi-${np} " "${OUT}" "${mode}"
        done
    else
        echo "  mpi: SKIP (not built)" | tee -a "${LOG}"
    fi

    # CUDA
    if [[ -x "${CUDA}" ]]; then
        OUT="/tmp/out_cuda_${mode}.bin"
        "${CUDA}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" > /dev/null 2>&1
        check "cuda  " "${OUT}" "${mode}"
    else
        echo "  cuda: SKIP (not built)" | tee -a "${LOG}"
    fi

done

# ── Summary ───────────────────────────────────────────────────────────────────
echo "" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"
echo "  RESULTS: ${PASS} PASS  /  ${FAIL} FAIL" | tee -a "${LOG}"
echo "  Log: ${LOG}" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"

[[ ${FAIL} -eq 0 ]] && exit 0 || exit 1
