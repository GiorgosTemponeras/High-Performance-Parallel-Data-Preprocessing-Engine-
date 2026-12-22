#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>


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

static void compute_stats(FILE *fin, long long N, int D,
                           long long block_rows,
                           double *block_buf, ColStats *stats)
{
    long long rows_done = 0;

    while (rows_done < N) {
        long long rows_this = block_rows;
        if (rows_done + rows_this > N)
            rows_this = N - rows_done;

        size_t elems = (size_t)rows_this * D;
        size_t rd = fread(block_buf, sizeof(double), elems, fin);
        if (rd != elems) die("fread failed in pass-1");

        for (long long r = 0; r < rows_this; r++) {
            const double *row = block_buf + r * D;
            for (int j = 0; j < D; j++) {
                double v = row[j];
                stats[j].sum    += v;
                stats[j].sum_sq += v * v;
                if (v < stats[j].min_val) stats[j].min_val = v;
                if (v > stats[j].max_val) stats[j].max_val = v;
            }
        }
        rows_done += rows_this;
    }

    for (int j = 0; j < D; j++) {
        stats[j].mean    = stats[j].sum / N;
        double var       = stats[j].sum_sq / N - stats[j].mean * stats[j].mean;
        if (var < 0.0) var = 0.0;        
        stats[j].std_dev = sqrt(var);
    }
}

static void apply_scaling(FILE *fin, FILE *fout,
                           long long N, int D,
                           long long block_rows,
                           double *block_buf, const ColStats *stats,
                           int mode_standard)
{
    long long rows_done = 0;

    while (rows_done < N) {
        long long rows_this = block_rows;
        if (rows_done + rows_this > N)
            rows_this = N - rows_done;

        size_t elems = (size_t)rows_this * D;
        size_t rd = fread(block_buf, sizeof(double), elems, fin);
        if (rd != elems) die("fread failed in pass-2");

        if (mode_standard) {
            for (long long r = 0; r < rows_this; r++) {
                double *row = block_buf + r * D;
                for (int j = 0; j < D; j++) {
                    double sd = stats[j].std_dev;
                    row[j]    = (sd > 0.0) ? (row[j] - stats[j].mean) / sd : 0.0;
                }
            }
        } else {
            for (long long r = 0; r < rows_this; r++) {
                double *row = block_buf + r * D;
                for (int j = 0; j < D; j++) {
                    double range = stats[j].max_val - stats[j].min_val;
                    row[j] = (range > 0.0) ?
                             (row[j] - stats[j].min_val) / range : 0.0;
                }
            }
        }

        size_t wr = fwrite(block_buf, sizeof(double), elems, fout);
        if (wr != elems) die("fwrite failed in pass-2");

        rows_done += rows_this;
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

    printf("=== Serial Scaler ===\n");
    printf("Input : %s\n", input_path);
    printf("Output: %s\n", output_path);
    printf("N=%lld  D=%d  mode=%s  block_rows=%lld\n",
           N, D, mode_str, block_rows);

    size_t buf_elems = (size_t)block_rows * D;
    double *block_buf = (double *)malloc(buf_elems * sizeof(double));
    if (!block_buf) die("malloc block_buf");

    ColStats *stats = (ColStats *)malloc(D * sizeof(ColStats));
    if (!stats) die("malloc stats");

    for (int j = 0; j < D; j++) {
        stats[j].sum    = 0.0;
        stats[j].sum_sq = 0.0;
        stats[j].min_val =  1e300;
        stats[j].max_val = -1e300;
        stats[j].mean    = 0.0;
        stats[j].std_dev = 0.0;
    }

    FILE *fin = fopen(input_path, "rb");
    if (!fin) die("cannot open input file");

    double t0 = now_sec();
    compute_stats(fin, N, D, block_rows, block_buf, stats);
    double t1 = now_sec();

    printf("\nPass 1 (stats)  : %.3f s\n", t1 - t0);
    printf("  col[0] mean=%.6f  std=%.6f  min=%.6f  max=%.6f\n",
           stats[0].mean, stats[0].std_dev, stats[0].min_val, stats[0].max_val);

    rewind(fin);                
    FILE *fout = fopen(output_path, "wb");
    if (!fout) die("cannot open output file");

    double t2 = now_sec();
    apply_scaling(fin, fout, N, D, block_rows, block_buf, stats, mode_standard);
    double t3 = now_sec();

    printf("Pass 2 (scaling): %.3f s\n", t3 - t2);
    printf("Total time      : %.3f s\n", t3 - t0);

    fclose(fin);
    fclose(fout);
    free(block_buf);
    free(stats);

    printf("Done.\n");
    return EXIT_SUCCESS;
}
