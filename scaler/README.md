# Παράλληλη Προεπεξεργασία Μεγάλου Όγκου Δεδομένων

Υλοποίηση παράλληλου συστήματος κανονικοποίησης αριθμητικών δεδομένων
(StandardScaler / MinMaxScaler) με Serial, SIMD, OpenMP, MPI και CUDA.

---

## Δομή αρχείων

```
scaler/
├── Makefile
├── README.md
├── generate_data.py        # παραγωγή δεδομένων
├── verify.py               # έλεγχος ορθότητας vs sklearn
├── run_experiments.sh      # εκτέλεση όλων των benchmarks
├── run_correctness.sh      # έλεγχος ορθότητας όλων των υλοποιήσεων
├── serial/
│   └── scaler_serial.c
├── simd/
│   └── scaler_simd.c
├── omp/
│   └── scaler_omp.c
├── mpi/
│   └── scaler_mpi.c
└── cuda/
    └── scaler_cuda.cu
```

---

## Απαιτήσεις

| Εργαλείο | Ελάχιστη έκδοση | Απαιτείται για |
|---|---|---|
| gcc | 9+ | serial, simd, omp |
| mpicc / OpenMPI | 4.0+ | mpi |
| nvcc / CUDA | 11.0+ | cuda |
| Python 3 | 3.8+ | generate_data, verify |
| numpy | 1.19+ | generate_data, verify |
| scikit-learn | 1.0+ | generate_data, verify |

Εγκατάσταση Python dependencies:
```bash
pip3 install scikit-learn numpy --user
```

---

## Compile

```bash
# Όλα εκτός CUDA και MPI
make all

# Μόνο serial
make serial

# Μόνο SIMD (AVX-512)
make simd

# Μόνο OpenMP
make omp

# MPI (χρειάζεται mpicc)
make mpi

# CUDA (χρειάζεται nvcc — προσαρμόστε -arch στο Makefile)
make cuda
# Για V100: nvcc -O3 -arch=sm_70 cuda/scaler_cuda.cu -o cuda/scaler_cuda
# Για A100: nvcc -O3 -arch=sm_80 cuda/scaler_cuda.cu -o cuda/scaler_cuda

# Καθαρισμός
make clean
```

---

## Παραγωγή Δεδομένων

```bash
# Small  (~256 MB)
python3 generate_data.py --samples 1000000  --features 32  \
        --output /scratch/$USER/data_small.bin  --dtype float64

# Medium (~2.56 GB)
python3 generate_data.py --samples 5000000  --features 64  \
        --output /scratch/$USER/data_medium.bin --dtype float64

# Large  (~10.24 GB)
python3 generate_data.py --samples 10000000 --features 128 \
        --output /scratch/$USER/data_large.bin  --dtype float64
```

> **Σημείωση:** Τα binary αρχεία δεδομένων ΔΕΝ συμπεριλαμβάνονται στο repository
> λόγω μεγέθους. Παράγονται με τα παραπάνω εντολές.

---

## Εκτέλεση Προγραμμάτων

### Γενική σύνταξη
```
./impl/scaler_impl input.bin output.bin N D mode [block_rows]
```

| Παράμετρος | Περιγραφή |
|---|---|
| `input.bin` | Αρχείο εισόδου (raw binary, float64, row-major) |
| `output.bin` | Αρχείο εξόδου |
| `N` | Αριθμός γραμμών |
| `D` | Αριθμός στηλών |
| `mode` | `standard` ή `minmax` |
| `block_rows` | (προαιρετικό) γραμμές ανά block, default=100000 |

### Serial
```bash
./serial/scaler_serial data.bin out.bin 10000000 128 standard
./serial/scaler_serial data.bin out.bin 10000000 128 minmax
```

### SIMD (AVX-512)
```bash
./simd/scaler_simd data.bin out.bin 10000000 128 standard
```

### OpenMP
```bash
# Ορίστε αριθμό threads με OMP_NUM_THREADS
OMP_NUM_THREADS=8  ./omp/scaler_omp data.bin out.bin 10000000 128 standard
OMP_NUM_THREADS=16 ./omp/scaler_omp data.bin out.bin 10000000 128 standard
```

### MPI
```bash
mpirun -n 4  ./mpi/scaler_mpi data.bin out.bin 10000000 128 standard
mpirun -n 16 ./mpi/scaler_mpi data.bin out.bin 10000000 128 standard
```

### CUDA
```bash
./cuda/scaler_cuda data.bin out.bin 10000000 128 standard
```

---

## Έλεγχος Ορθότητας

### Αυτόματος έλεγχος όλων των υλοποιήσεων
```bash
bash run_correctness.sh /scratch/$USER
```
Αποθηκεύει αποτελέσματα στο `results/correctness.log`.

### Χειροκίνητος έλεγχος μιας υλοποίησης
```bash
python3 verify.py \
    --input  data.bin \
    --output out.bin \
    --N 10000000 --D 128 \
    --mode standard
```
Τυπώνει Max/Mean absolute error και PASS/FAIL.

---

## Εκτέλεση Πειραμάτων (Benchmarks)

### Αυτόματη εκτέλεση όλων
```bash
bash run_experiments.sh /scratch/$USER
```
Αποθηκεύει:
- `results/timings.csv` — χρόνοι σε μορφή CSV
- `results/experiments.log` — πλήρες log

### Χειροκίνητη εκτέλεση για συγκεκριμένο dataset

```bash
# Serial
./serial/scaler_serial /scratch/$USER/data_large.bin /scratch/$USER/out.bin \
    10000000 128 standard

# OMP με διάφορα threads
for t in 1 2 4 8 16; do
    OMP_NUM_THREADS=$t ./omp/scaler_omp \
        /scratch/$USER/data_large.bin /scratch/$USER/out.bin \
        10000000 128 standard
done

# MPI με διάφορα processes
for n in 1 2 4 8 16; do
    mpirun -n $n ./mpi/scaler_mpi \
        /scratch/$USER/data_large.bin /scratch/$USER/out.bin \
        10000000 128 standard
done
```

---

## Περιγραφή Υλοποιήσεων

### Serial (`scaler_serial.c`)
Υλοποίηση αναφοράς. Δύο φάσεις:
- **Φάση 1:** block-by-block ανάγνωση, υπολογισμός sum/sum²/min/max ανά στήλη
- **Φάση 2:** block-by-block ανάγνωση, εφαρμογή scaling, εγγραφή εξόδου

### SIMD (`scaler_simd.c`)
Χρησιμοποιεί AVX-512 (8 doubles/κύκλο) ή AVX2 (4 doubles/κύκλο):
- **Φάση 1:** row-major traversal με `_mm512_loadu_pd` σε 8 συνεχόμενες στήλες
- **Φάση 2:** `x' = (x - a) * b` με vectorised subtract/multiply

### OpenMP (`scaler_omp.c`)
Παράλληλος υπολογισμός σε multi-core:
- **Φάση 1:** `#pragma omp parallel for` πάνω σε rows, private accumulators ανά thread
- **Φάση 2:** `#pragma omp parallel for` πάνω σε rows (row-independent)

### MPI (`scaler_mpi.c`)
Κατανεμημένη εκτέλεση σε multiple processes:
- Κάθε rank διαβάζει ανεξάρτητα το δικό του subset γραμμών (parallel I/O)
- `MPI_Allreduce` για global statistics (SUM/MIN/MAX)
- Κάθε rank γράφει στο σωστό byte offset του output file

### CUDA (`scaler_cuda.cu`)
GPU acceleration με Tesla V100:
- **Φάση 1:** `partial_stats_kernel` — warp shuffle reductions ανά (στήλη, tile)
- **Φάση 2:** `scale_kernel` — 2D grid (rows × cols), coalesced memory access
- Pinned host memory για γρήγορα H↔D transfers
- Block-by-block για datasets μεγαλύτερα από GPU memory

---

## Σημειώσεις

- Τα αρχεία εισόδου/εξόδου είναι raw binary, float64, row-major, χωρίς header.
- Η out-of-core επεξεργασία υποστηρίζεται μέσω `block_rows` parameter.
- Για CUDA στο krylov100 (V100, CC 7.0): `nvcc -arch=sm_70`
- Το `/scratch` filesystem έχει 278 GB ελεύθερο χώρο για τα datasets.
