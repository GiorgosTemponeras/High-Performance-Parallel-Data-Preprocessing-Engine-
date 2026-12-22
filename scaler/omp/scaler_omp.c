#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>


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

static void compute_stats_block(const double *block, long long rows, int D,
                                 ColStats *stats)
{

#pragma omp parallel for schedule(static)
    for (int j = 0; j < D; j++) {
        double local_sum    = 0.0;
        double local_sum_sq = 0.0;
        double local_min    =  1e300;
        double local_max    = -1e300;

        for (long long r = 0; r < rows; r++) {
            double v = block[r * D + j];
            local_sum    += v;
            local_sum_sq += v * v;
            if (v < local_min) local_min = v;
            if (v > local_max) local_max = v;
        }

        /* safe: each thread writes to a distinct j */
        stats[j].sum    += local_sum;
        stats[j].sum_sq += local_sum_sq;
        if (local_min < stats[j].min_val) stats[j].min_val = local_min;
        if (local_max > stats[j].max_val) stats[j].max_val = local_max;
    }
}


static void apply_scaling_block(double *block, long long rows, int D,
                                 const double *param_a,
                                 const double *param_b)
{
#pragma omp parallel for schedule(static)
    for (long long r = 0; r < rows; r++) {
        double *row = block + r * D;
        for (int j = 0; j < D; j++)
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

    int nthreads = omp_get_max_threads();
    printf("=== OpenMP Scaler ===\n");
    printf("Threads: %d\n", nthreads);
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
        compute_stats_block(block_buf, rows_this, D, stats);
        rows_done += rows_this;
    }
    double t1 = now_sec();

    for (int j = 0; j < D; j++) {
        stats[j].mean    = stats[j].sum / (double)N;
        double var       = stats[j].sum_sq / (double)N - stats[j].mean * stats[j].mean;
        if (var < 0.0) var = 0.0;
        stats[j].std_dev = sqrt(var);
    }

    printf("Pass 1 (stats)  : %.3f s\n", t1 - t0);
    printf("  col[0] mean=%.6f  std=%.6f  min=%.6f  max=%.6f\n",
           stats[0].mean, stats[0].std_dev, stats[0].min_val, stats[0].max_val);

    double *param_a = (double *)aligned_alloc(64, D * sizeof(double));
    double *param_b = (double *)aligned_alloc(64, D * sizeof(double));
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
        apply_scaling_block(block_buf, rows_this, D, param_a, param_b);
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