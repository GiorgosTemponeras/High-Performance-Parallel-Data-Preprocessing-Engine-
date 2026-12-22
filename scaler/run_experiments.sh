#!/bin/bash
# =============================================================================
# run_experiments.sh
#
# Usage:
#   bash run_experiments.sh /scratch/hpcgrp25
# =============================================================================

set -euo pipefail

SCRATCH="${1:-/scratch/hpcgrp25}"
SCALER_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS_DIR="${SCALER_DIR}/results"
LOG="${RESULTS_DIR}/experiments.log"
CSV="${RESULTS_DIR}/timings.csv"

mkdir -p "${RESULTS_DIR}"

# ── Binaries ──────────────────────────────────────────────────────────────────
SERIAL="${SCALER_DIR}/serial/scaler_serial"
SIMD="${SCALER_DIR}/simd/scaler_simd"
OMP="${SCALER_DIR}/omp/scaler_omp"
MPI="${SCALER_DIR}/mpi/scaler_mpi"
CUDA="${SCALER_DIR}/cuda/scaler_cuda"

OMP_THREADS=(1 2 4 8 16)
MPI_PROCS=(1 2 4 8 16)
MODES=(standard minmax)
BLOCK_ROWS=100000

# ── Datasets ──────────────────────────────────────────────────────────────────
# format: "label N D"
DATASETS=(
    "small   1000000   32"
    "medium  5000000   64"
    "large   10000000  128"
)

# ── Helper: extract "Total time : X.XXX s" from program output ───────────────
extract_time() {
    grep -i "total time" | grep -oP '[\d.]+ s' | grep -oP '[\d.]+'
}

# ── Helper: run one experiment ────────────────────────────────────────────────
# run_bench LABEL CMD...
run_bench() {
    local label="$1"; shift
    echo -n "  ${label} ... " | tee -a "${LOG}"
    local t_start t_end elapsed output
    t_start=$(date +%s%N)
    output=$("$@" 2>&1) || { echo "FAILED" | tee -a "${LOG}"; echo "${output}" >> "${LOG}"; return 1; }
    t_end=$(date +%s%N)
    elapsed=$(echo "scale=3; (${t_end} - ${t_start}) / 1000000000" | bc)
    local total
    total=$(echo "${output}" | extract_time || echo "${elapsed}")
    echo "${total} s" | tee -a "${LOG}"
    echo "${total}"
}

# ── Write CSV header ──────────────────────────────────────────────────────────
echo "dataset,N,D,mode,impl,config,pass1_s,pass2_s,total_s" > "${CSV}"

# Helper to append a CSV row (pass1 and pass2 parsed from output)
append_csv() {
    local dataset="$1" N="$2" D="$3" mode="$4" impl="$5" config="$6" output="$7"
    local p1 p2 tot
    p1=$(echo "${output}" | grep -i "pass 1" | grep -oP '[\d.]+(?= s)' | head -1 || echo "")
    p2=$(echo "${output}" | grep -i "pass 2" | grep -oP '[\d.]+(?= s)' | head -1 || echo "")
    tot=$(echo "${output}" | grep -i "total"  | grep -oP '[\d.]+(?= s)' | head -1 || echo "")
    echo "${dataset},${N},${D},${mode},${impl},${config},${p1},${p2},${tot}" >> "${CSV}"
}

# =============================================================================
echo "============================================================" | tee -a "${LOG}"
echo "  Parallel Scaler — Experiment Runner" | tee -a "${LOG}"
echo "  $(date)" | tee -a "${LOG}"
echo "  Scratch: ${SCRATCH}" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"

# =============================================================================
# STEP 1 — Generate datasets
# =============================================================================
echo "" | tee -a "${LOG}"
echo "── Generating datasets ──────────────────────────────────────" | tee -a "${LOG}"

for entry in "${DATASETS[@]}"; do
    read -r label N D <<< "${entry}"
    BIN="${SCRATCH}/data_${label}.bin"
    if [[ -f "${BIN}" ]]; then
        echo "  [skip] ${BIN} already exists" | tee -a "${LOG}"
    else
        echo -n "  Generating ${label} (N=${N}, D=${D}) ... " | tee -a "${LOG}"
        python3 "${SCALER_DIR}/generate_data.py" \
            --samples "${N}" --features "${D}" \
            --output "${BIN}" --dtype float64 >> "${LOG}" 2>&1
        echo "done ($(du -sh "${BIN}" | cut -f1))" | tee -a "${LOG}"
    fi
done

# =============================================================================
# STEP 2 — Benchmarks
# =============================================================================
for entry in "${DATASETS[@]}"; do
    read -r label N D <<< "${entry}"
    BIN="${SCRATCH}/data_${label}.bin"
    OUT="${SCRATCH}/out_bench.bin"

    echo "" | tee -a "${LOG}"
    echo "── Dataset: ${label}  N=${N}  D=${D} ──────────────────────────" | tee -a "${LOG}"

    for mode in "${MODES[@]}"; do
        echo "  Mode: ${mode}" | tee -a "${LOG}"

        # Serial
        if [[ -x "${SERIAL}" ]]; then
            out=$("${SERIAL}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" "${BLOCK_ROWS}" 2>&1)
            echo "    serial: $(echo "${out}" | grep -i total | grep -oP '[\d.]+(?= s)') s" | tee -a "${LOG}"
            append_csv "${label}" "${N}" "${D}" "${mode}" "serial" "1" "${out}"
        fi

        # SIMD
        if [[ -x "${SIMD}" ]]; then
            out=$("${SIMD}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" "${BLOCK_ROWS}" 2>&1)
            echo "    simd:   $(echo "${out}" | grep -i total | grep -oP '[\d.]+(?= s)') s" | tee -a "${LOG}"
            append_csv "${label}" "${N}" "${D}" "${mode}" "simd" "1" "${out}"
        fi

        # OpenMP
        if [[ -x "${OMP}" ]]; then
            for nt in "${OMP_THREADS[@]}"; do
                out=$(OMP_NUM_THREADS="${nt}" "${OMP}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" "${BLOCK_ROWS}" 2>&1)
                echo "    omp-${nt}: $(echo "${out}" | grep -i total | grep -oP '[\d.]+(?= s)') s" | tee -a "${LOG}"
                append_csv "${label}" "${N}" "${D}" "${mode}" "omp" "${nt}" "${out}"
            done
        fi

        # MPI
        if [[ -x "${MPI}" ]]; then
            for np in "${MPI_PROCS[@]}"; do
                out=$(mpirun -n "${np}" "${MPI}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" "${BLOCK_ROWS}" 2>&1)
                echo "    mpi-${np}: $(echo "${out}" | grep -i total | grep -oP '[\d.]+(?= s)') s" | tee -a "${LOG}"
                append_csv "${label}" "${N}" "${D}" "${mode}" "mpi" "${np}" "${out}"
            done
        fi

        # CUDA
        if [[ -x "${CUDA}" ]]; then
            out=$("${CUDA}" "${BIN}" "${OUT}" "${N}" "${D}" "${mode}" "${BLOCK_ROWS}" 2>&1)
            echo "    cuda:   $(echo "${out}" | grep -i total | grep -oP '[\d.]+(?= s)') s" | tee -a "${LOG}"
            append_csv "${label}" "${N}" "${D}" "${mode}" "cuda" "gpu" "${out}"
        fi

    done
done

# =============================================================================
echo "" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"
echo "  Done. Results saved to:" | tee -a "${LOG}"
echo "    ${CSV}" | tee -a "${LOG}"
echo "    ${LOG}" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"

# Print CSV summary
echo ""
echo "=== Timing Summary (CSV) ==="
cat "${CSV}"
