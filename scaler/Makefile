# =============================================================================
# Makefile – Parallel Data Preprocessing (StandardScaler / MinMaxScaler)
# =============================================================================
#
# Targets:
#   make all        – build serial, simd, omp  (CUDA and MPI require extras)
#   make serial     – serial reference
#   make simd       – SIMD (AVX2 / AVX-512)
#   make omp        – OpenMP
#   make mpi        – MPI  (requires mpicc)
#   make cuda       – CUDA (requires nvcc)
#   make clean      – remove binaries and object files
#
# Override compiler flags:
#   make simd EXTRA_CFLAGS="-mavx2"
# =============================================================================

CC      = gcc
MPICC   = mpicc
NVCC    = nvcc

# Common flags
CFLAGS_COMMON  = -O3 -march=native -ffast-math -Wall -Wextra -lm
OMP_FLAG       = -fopenmp

# AVX-512 or AVX2 (detected at build time via cpp macros)
SIMD_FLAGS     = -mavx512f -mavx512dq -mfma
# Fall back to AVX2 if AVX-512 is not available on your machine:
# SIMD_FLAGS   = -mavx2 -mfma

NVCC_FLAGS     = -O3 -arch=sm_80   # adjust for your GPU

EXTRA_CFLAGS  ?=

# ---- output binary locations ----
SERIAL_BIN = serial/scaler_serial
SIMD_BIN   = simd/scaler_simd
OMP_BIN    = omp/scaler_omp
MPI_BIN    = mpi/scaler_mpi
CUDA_BIN   = cuda/scaler_cuda

.PHONY: all serial simd omp mpi cuda clean help

all: serial simd omp
	@echo ""
	@echo "Built: serial  simd  omp"
	@echo "For MPI : make mpi   (requires mpicc)"
	@echo "For CUDA: make cuda  (requires nvcc)"

# ---- serial ----
serial: $(SERIAL_BIN)
$(SERIAL_BIN): serial/scaler_serial.c
	@mkdir -p serial
	$(CC) $(CFLAGS_COMMON) $(EXTRA_CFLAGS) $< -o $@
	@echo "Built: $@"

# ---- SIMD ----
simd: $(SIMD_BIN)
$(SIMD_BIN): simd/scaler_simd.c
	@mkdir -p simd
	$(CC) $(CFLAGS_COMMON) $(SIMD_FLAGS) $(EXTRA_CFLAGS) $< -o $@
	@echo "Built: $@"

# ---- OpenMP ----
omp: $(OMP_BIN)
$(OMP_BIN): omp/scaler_omp.c
	@mkdir -p omp
	$(CC) $(CFLAGS_COMMON) $(OMP_FLAG) $(EXTRA_CFLAGS) $< -o $@
	@echo "Built: $@"

# ---- MPI ----
mpi: $(MPI_BIN)
$(MPI_BIN): mpi/scaler_mpi.c
	@mkdir -p mpi
	$(MPICC) $(CFLAGS_COMMON) $(EXTRA_CFLAGS) $< -o $@
	@echo "Built: $@"

# ---- CUDA ----
cuda: $(CUDA_BIN)
$(CUDA_BIN): cuda/scaler_cuda.cu
	@mkdir -p cuda
	$(NVCC) $(NVCC_FLAGS) $< -o $@
	@echo "Built: $@"

# ---- clean ----
clean:
	rm -f $(SERIAL_BIN) $(SIMD_BIN) $(OMP_BIN) $(MPI_BIN) $(CUDA_BIN)
	@echo "Cleaned."

# ---- help ----
help:
	@echo "Targets: all  serial  simd  omp  mpi  cuda  clean"
	@echo ""
	@echo "Examples:"
	@echo "  make all"
	@echo "  make omp OMP_FLAG=-fopenmp"
	@echo "  make cuda NVCC_FLAGS='-O3 -arch=sm_75'"
	@echo ""
	@echo "Run serial:"
	@echo "  ./serial/scaler_serial data.bin out.bin 1000000 32 standard"
	@echo ""
	@echo "Run OpenMP (8 threads):"
	@echo "  OMP_NUM_THREADS=8 ./omp/scaler_omp data.bin out.bin 1000000 32 standard"
	@echo ""
	@echo "Run MPI (4 processes):"
	@echo "  mpirun -n 4 ./mpi/scaler_mpi data.bin out.bin 1000000 32 standard"
	@echo ""
	@echo "Verify output:"
	@echo "  python3 verify.py --input data.bin --output out.bin \\"
	@echo "          --N 1000000 --D 32 --mode standard"
	@echo ""
	@echo "Benchmark all:"
	@echo "  python3 benchmark.py --mode standard"
