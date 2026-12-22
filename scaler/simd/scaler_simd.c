#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#  include <immintrin.h>
#  define USE_AVX512 1
#  define VLEN       8         
#elif defined(__AVX2__)
#  include <immintrin.h>
#  define USE_AVX2   1
#  define VLEN       4         
#else
#  warning "No AVX support detected; falling back to scalar code"
#  define VLEN 1
#endif


static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void die(const char *msg)
{
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(EXIT_FAILURE);
}


typedef struct {
    double sum;
    double sum_sq;
    double min_val;
    double max_val;
    double mean;
    double std_dev;
} ColStats;

static void compute_stats_simd(const double *block, long long rows, int D,
                                ColStats *stats)
{

    double *wsum    = (double *)aligned_alloc(64, (size_t)((D + VLEN - 1) / VLEN * VLEN) * sizeof(double));
    double *wsum_sq = (double *)aligned_alloc(64, (size_t)((D + VLEN - 1) / VLEN * VLEN) * sizeof(double));
    double *wmin    = (double *)aligned_alloc(64, (size_t)((D + VLEN - 1) / VLEN * VLEN) * sizeof(double));
    double *wmax    = (double *)aligned_alloc(64, (size_t)((D + VLEN - 1) / VLEN * VLEN) * sizeof(double));

    for (int j = 0; j < D; j++) {
        wsum[j]    = 0.0;
        wsum_sq[j] = 0.0;
        wmin[j]    =  1e300;
        wmax[j]    = -1e300;
    }

#if defined(USE_AVX512)
    for (long long r = 0; r < rows; r++) {
        const double *row = block + r * D;
        int j = 0;
        for (; j <= D - VLEN; j += VLEN) {
            __m512d v   = _mm512_loadu_pd(row   + j);   
            __m512d s   = _mm512_loadu_pd(wsum   + j);
            __m512d sq  = _mm512_loadu_pd(wsum_sq + j);
            __m512d mn  = _mm512_loadu_pd(wmin   + j);
            __m512d mx  = _mm512_loadu_pd(wmax   + j);

            s  = _mm512_add_pd(s, v);
            sq = _mm512_fmadd_pd(v, v, sq);
            mn = _mm512_min_pd(mn, v);
            mx = _mm512_max_pd(mx, v);

            _mm512_storeu_pd(wsum    + j, s);
            _mm512_storeu_pd(wsum_sq + j, sq);
            _mm512_storeu_pd(wmin    + j, mn);
            _mm512_storeu_pd(wmax    + j, mx);
        }
        for (; j < D; j++) {
            double v = row[j];
            wsum[j]    += v;
            wsum_sq[j] += v * v;
            if (v < wmin[j]) wmin[j] = v;
            if (v > wmax[j]) wmax[j] = v;
        }
    }

#elif defined(USE_AVX2)
    for (long long r = 0; r < rows; r++) {
        const double *row = block + r * D;
        int j = 0;
        for (; j <= D - VLEN; j += VLEN) {
            __m256d v   = _mm256_loadu_pd(row    + j);  /* 4 contiguous cols */
            __m256d s   = _mm256_loadu_pd(wsum   + j);
            __m256d sq  = _mm256_loadu_pd(wsum_sq + j);
            __m256d mn  = _mm256_loadu_pd(wmin   + j);
            __m256d mx  = _mm256_loadu_pd(wmax   + j);

            s  = _mm256_add_pd(s, v);
            sq = _mm256_fmadd_pd(v, v, sq);
            mn = _mm256_min_pd(mn, v);
            mx = _mm256_max_pd(mx, v);

            _mm256_storeu_pd(wsum    + j, s);
            _mm256_storeu_pd(wsum_sq + j, sq);
            _mm256_storeu_pd(wmin    + j, mn);
            _mm256_storeu_pd(wmax    + j, mx);
        }
        for (; j < D; j++) {
            double v = row[j];
            wsum[j]    += v;
            wsum_sq[j] += v * v;
            if (v < wmin[j]) wmin[j] = v;
            if (v > wmax[j]) wmax[j] = v;
        }
    }

#else
    for (long long r = 0; r < rows; r++) {
        const double *row = block + r * D;
        for (int j = 0; j < D; j++) {
            double v = row[j];
            wsum[j]    += v;
            wsum_sq[j] += v * v;
            if (v < wmin[j]) wmin[j] = v;
            if (v > wmax[j]) wmax[j] = v;
        }
    }
#endif

    for (int j = 0; j < D; j++) {
        stats[j].sum    += wsum[j];
        stats[j].sum_sq += wsum_sq[j];
        if (wmin[j] < stats[j].min_val) stats[j].min_val = wmin[j];
        if (wmax[j] > stats[j].max_val) stats[j].max_val = wmax[j];
    }

    free(wsum); free(wsum_sq); free(wmin); free(wmax);
}

static void apply_standard_simd(double *block, long long rows, int D,
                                 const ColStats *stats)
{
    for (long long r = 0; r < rows; r++) {
        double *row = block + r * D;
        int j = 0;
#if defined(USE_AVX512)
        for (; j + VLEN <= D; j += VLEN) {
            __m512d v   = _mm512_loadu_pd(row + j);
            __m512d mu  = _mm512_loadu_pd(&stats[j].mean);   
            (void)v; (void)mu;
            break;
        }
        j = 0;

        for (; j < D; j++) {
            double sd = stats[j].std_dev;
            row[j] = (sd > 0.0) ? (row[j] - stats[j].mean) / sd : 0.0;
        }
#elif defined(USE_AVX2)
        for (; j < D; j++) {
            double sd = stats[j].std_dev;
            row[j] = (sd > 0.0) ? (row[j] - stats[j].mean) / sd : 0.0;
        }
#else
        for (; j < D; j++) {
            double sd = stats[j].std_dev;
            row[j] = (sd > 0.0) ? (row[j] - stats[j].mean) / sd : 0.0;
        }
#endif
    }
}


static void apply_scaling_simd(double *block, long long rows, int D,
                                const double *param_a, 
                                const double *param_b,  
                                int mode_standard)
{
    (void)mode_standard;   

    for (long long r = 0; r < rows; r++) {
        double *row = block + r * D;
        int j = 0;

#if defined(USE_AVX512)
        for (; j + VLEN <= D; j += VLEN) {
            __m512d x  = _mm512_loadu_pd(row + j);
            __m512d a  = _mm512_loadu_pd(param_a + j);
            __m512d b  = _mm512_loadu_pd(param_b + j);
            __m512d xp = _mm512_mul_pd(_mm512_sub_pd(x, a), b);
            _mm512_storeu_pd(row + j, xp);
        }
#elif defined(USE_AVX2)
        for (; j + VLEN <= D; j += VLEN) {
            __m256d x  = _mm256_loadu_pd(row + j);
            __m256d a  = _mm256_loadu_pd(param_a + j);
            __m256d b  = _mm256_loadu_pd(param_b + j);
            __m256d xp = _mm256_mul_pd(_mm256_sub_pd(x, a), b);
            _mm256_storeu_pd(row + j, xp);
        }
#endif
        for (; j < D; j++)
            row[j] = (row[j] - param_a[j]) * param_b[j];
    }
}


int main(int argc, char *argv[])
{
    if (argc < 6) {
        fprintf(stderr,
            "Usage: %s input.bin output.bin N D mode [block_rows]\n"
            "  mode: standard | minmax\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *input_path  = argv[1];
    const char *output_path = argv[2];
    long long   N           = atoll(argv[3]);
    int         D           = atoi(argv[4]);
    const char *mode_str    = argv[5];
    long long   block_rows  = (argc >= 7) ? atoll(argv[6]) : 100000LL;

    int mode_standard = (strcmp(mode_str, "standard") == 0);
    if (!mode_standard && strcmp(mode_str, "minmax") != 0)
        die("mode must be 'standard' or 'minmax'");

#if defined(USE_AVX512)
    printf("=== SIMD Scaler (AVX-512, VLEN=%d) ===\n", VLEN);
#elif defined(USE_AVX2)
    printf("=== SIMD Scaler (AVX2, VLEN=%d) ===\n", VLEN);
#else
    printf("=== SIMD Scaler (scalar fallback) ===\n");
#endif
    printf("N=%lld  D=%d  mode=%s  block_rows=%lld\n",
           N, D, mode_str, block_rows);

    size_t buf_elems = (size_t)block_rows * D;
    double *block_buf = (double *)aligned_alloc(64, buf_elems * sizeof(double));
    if (!block_buf) die("aligned_alloc block_buf");

    ColStats *stats = (ColStats *)malloc(D * sizeof(ColStats));
    if (!stats) die("malloc stats");
    for (int j = 0; j < D; j++) {
        stats[j].sum    = 0.0;
        stats[j].sum_sq = 0.0;
        stats[j].min_val =  1e300;
        stats[j].max_val = -1e300;
    }

    FILE *fin = fopen(input_path, "rb");
    if (!fin) die("cannot open input file");

    double t0 = now_sec();
    long long rows_done = 0;
    while (rows_done < N) {
        long long rows_this = block_rows;
        if (rows_done + rows_this > N) rows_this = N - rows_done;
        size_t elems = (size_t)rows_this * D;
        if (fread(block_buf, sizeof(double), elems, fin) != elems)
            die("fread pass-1");
        compute_stats_simd(block_buf, rows_this, D, stats);
        rows_done += rows_this;
    }
    double t1 = now_sec();

    for (int j = 0; j < D; j++) {
        stats[j].mean    = stats[j].sum / N;
        double var       = stats[j].sum_sq / N - stats[j].mean * stats[j].mean;
        if (var < 0.0) var = 0.0;
        stats[j].std_dev = sqrt(var);
    }

    printf("Pass 1 (stats)  : %.3f s\n", t1 - t0);
    printf("  col[0] mean=%.6f  std=%.6f  min=%.6f  max=%.6f\n",
           stats[0].mean, stats[0].std_dev, stats[0].min_val, stats[0].max_val);

    double *param_a  = (double *)aligned_alloc(64, D * sizeof(double));
    double *param_b  = (double *)aligned_alloc(64, D * sizeof(double));
    if (!param_a || !param_b) die("aligned_alloc params");

    for (int j = 0; j < D; j++) {
        if (mode_standard) {
            param_a[j] = stats[j].mean;
            param_b[j] = (stats[j].std_dev > 0.0) ? 1.0 / stats[j].std_dev : 0.0;
        } else {
            double range = stats[j].max_val - stats[j].min_val;
            param_a[j]   = stats[j].min_val;
            param_b[j]   = (range > 0.0) ? 1.0 / range : 0.0;
        }
    }

    rewind(fin);
    FILE *fout = fopen(output_path, "wb");
    if (!fout) die("cannot open output file");

    double t2 = now_sec();
    rows_done = 0;
    while (rows_done < N) {
        long long rows_this = block_rows;
        if (rows_done + rows_this > N) rows_this = N - rows_done;
        size_t elems = (size_t)rows_this * D;
        if (fread(block_buf, sizeof(double), elems, fin) != elems)
            die("fread pass-2");
        apply_scaling_simd(block_buf, rows_this, D, param_a, param_b, mode_standard);
        if (fwrite(block_buf, sizeof(double), elems, fout) != elems)
            die("fwrite pass-2");
        rows_done += rows_this;
    }
    double t3 = now_sec();

    printf("Pass 2 (scaling): %.3f s\n", t3 - t2);
    printf("Total time      : %.3f s\n", t3 - t0);

    fclose(fin); fclose(fout);
    free(block_buf); free(stats); free(param_a); free(param_b);
    printf("Done.\n");
    return EXIT_SUCCESS;
}