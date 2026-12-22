#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

#define DEFAULT_BLOCK_ROWS 100000L


static double wtime(void) { return MPI_Wtime(); }



static void get_row_range(long long N, int rank, int nprocs,
                          long long *row_start, long long *row_count)
{
    long long base = N / nprocs;
    long long rem  = N % nprocs;
    *row_start = (long long)rank * base + (rank < (int)rem ? rank : rem);
    *row_count = base + (rank < (int)rem ? 1 : 0);
}


int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc < 6) {
        if (rank == 0)
            fprintf(stderr,
                    "Usage: %s input.bin output.bin N D mode [block_rows]\n",
                    argv[0]);
        MPI_Finalize(); return EXIT_FAILURE;
    }

    const char *in_path    = argv[1];
    const char *out_path   = argv[2];
    const long long N          = atoll(argv[3]);
    const int       D          = atoi(argv[4]);
    const char     *mode_str   = argv[5];
    const long long block_rows = (argc >= 7) ? atoll(argv[6]) : DEFAULT_BLOCK_ROWS;

    int mode_standard;
    if      (strcmp(mode_str, "standard") == 0) mode_standard = 1;
    else if (strcmp(mode_str, "minmax")   == 0) mode_standard = 0;
    else {
        if (rank == 0)
            fprintf(stderr, "Error: mode must be 'standard' or 'minmax'.\n");
        MPI_Finalize(); return EXIT_FAILURE;
    }

    long long row_start, local_N;
    get_row_range(N, rank, nprocs, &row_start, &local_N);

    if (rank == 0) {
        printf("=== MPI Scaler ===\n");
        printf("Processes  : %d\n", nprocs);
        printf("N=%ld  D=%d  mode=%s  block_rows=%ld\n",
               N, D, mode_str, block_rows);
    }

  
    double *l_sum    = (double *)calloc(D, sizeof(double));
    double *l_sum_sq = (double *)calloc(D, sizeof(double));
    double *l_min    = (double *)malloc((size_t)D * sizeof(double));
    double *l_max    = (double *)malloc((size_t)D * sizeof(double));

  
    double *g_sum    = (double *)calloc(D, sizeof(double));
    double *g_sum_sq = (double *)calloc(D, sizeof(double));
    double *g_min    = (double *)malloc((size_t)D * sizeof(double));
    double *g_max    = (double *)malloc((size_t)D * sizeof(double));
    double *g_mean   = (double *)malloc((size_t)D * sizeof(double));
    double *g_std    = (double *)malloc((size_t)D * sizeof(double));
    double *shift    = (double *)malloc((size_t)D * sizeof(double));
    double *divisor  = (double *)malloc((size_t)D * sizeof(double));

    if (!l_sum || !l_sum_sq || !l_min || !l_max ||
        !g_sum || !g_sum_sq || !g_min || !g_max ||
        !g_mean || !g_std || !shift || !divisor) {
        fprintf(stderr, "Rank %d: malloc failure\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int j = 0; j < D; j++) { l_min[j] = 1e300; l_max[j] = -1e300; }

    double *blk = (double *)malloc((size_t)block_rows * D * sizeof(double));
    if (!blk) { fprintf(stderr, "Rank %d: malloc block\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }


    double t0 = wtime();

    FILE *fin = fopen(in_path, "rb");
    if (!fin) {
        fprintf(stderr, "Rank %d: cannot open %s\n", rank, in_path);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }


    long long byte_offset = (long long)row_start * D * (long long)sizeof(double);
    if (fseeko(fin, (off_t)byte_offset, SEEK_SET) != 0) {
        fprintf(stderr, "Rank %d: fseeko failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    long long local_done = 0;
    while (local_done < local_N) {

        long long to_read = (local_N - local_done < block_rows)
                       ? local_N - local_done : block_rows;
        size_t n_elem = (size_t)to_read * D;

        if (fread(blk, sizeof(double), n_elem, fin) != n_elem) {
            fprintf(stderr, "Rank %d: short read phase 1\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        for (long long i = 0; i < to_read; i++) {
            const double *row = blk + (size_t)i * D;
            for (int j = 0; j < D; j++) {
                double v = row[j];
                l_sum[j]    += v;
                l_sum_sq[j] += v * v;
                if (v < l_min[j]) l_min[j] = v;
                if (v > l_max[j]) l_max[j] = v;
            }
        }
        local_done += to_read;
    }
    fclose(fin);


    MPI_Allreduce(l_sum,    g_sum,    D, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(l_sum_sq, g_sum_sq, D, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(l_min,    g_min,    D, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(l_max,    g_max,    D, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);


    double inv_N = 1.0 / (double)N;
    for (int j = 0; j < D; j++) {
        g_mean[j]  = g_sum[j] * inv_N;
        double var = g_sum_sq[j] * inv_N - g_mean[j] * g_mean[j];
        g_std[j]   = sqrt(var < 0.0 ? 0.0 : var);
    }

    double t1 = wtime();
    if (rank == 0)
        printf("Pass 1 (stats)  : %.3f s\n", t1 - t0);

    /* Pre-compute scaling parameters */
    for (int j = 0; j < D; j++) {
        if (mode_standard) {
            shift[j]   = g_mean[j];
            divisor[j] = (g_std[j] > 0.0) ? g_std[j] : 1.0;
        } else {
            double range = g_max[j] - g_min[j];
            shift[j]   = g_min[j];
            divisor[j] = (range > 0.0) ? range : 1.0;
        }
    }

   
    if (rank == 0) {
        FILE *tmp = fopen(out_path, "wb");
        if (!tmp) { perror("create output"); MPI_Abort(MPI_COMM_WORLD, 1); }
        fclose(tmp);
    }
    MPI_Barrier(MPI_COMM_WORLD);   /* all ranks wait until file exists */

    fin = fopen(in_path, "rb");
    if (!fin) { fprintf(stderr, "Rank %d: fopen in phase 2\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }

    FILE *fout = fopen(out_path, "r+b");
    if (!fout) { fprintf(stderr, "Rank %d: fopen out phase 2\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }

    
    if (fseeko(fin,  (off_t)byte_offset, SEEK_SET) != 0 ||
        fseeko(fout, (off_t)byte_offset, SEEK_SET) != 0) {
        fprintf(stderr, "Rank %d: fseeko phase 2\n", rank); MPI_Abort(MPI_COMM_WORLD, 1);
    }

    local_done = 0;
    while (local_done < local_N) {

        long long to_read = (local_N - local_done < block_rows)
                       ? local_N - local_done : block_rows;
        size_t n_elem = (size_t)to_read * D;

        if (fread(blk, sizeof(double), n_elem, fin) != n_elem) {
            fprintf(stderr, "Rank %d: short read phase 2\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        for (long long i = 0; i < to_read; i++) {
            double *row = blk + (size_t)i * D;
            for (int j = 0; j < D; j++)
                row[j] = (row[j] - shift[j]) / divisor[j];
        }

        if (fwrite(blk, sizeof(double), n_elem, fout) != n_elem) {
            fprintf(stderr, "Rank %d: short write phase 2\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        local_done += to_read;
    }

    MPI_Barrier(MPI_COMM_WORLD); 
    double t2 = wtime();          

    fclose(fin);
    fclose(fout);

    if (rank == 0) {
        printf("Pass 2 (scaling): %.3f s\n", t2 - t1);
        printf("Total time      : %.3f s\n", t2 - t0);
        int show = (D < 5) ? D : 5;
        printf("  col[0] mean=%.6f  min=%.6f  max=%.6f\n",
               g_mean[0], g_min[0], g_max[0]);
        printf("\nSample statistics (first %d cols):\n", show);
        printf("  %-5s %14s %14s %14s %14s\n", "Col","Mean","Std","Min","Max");
        for (int j = 0; j < show; j++)
            printf("  %-5d %14.6g %14.6g %14.6g %14.6g\n",
                   j, g_mean[j], g_std[j], g_min[j], g_max[j]);
        printf("Done.\n");
    }

    free(blk);
    free(l_sum); free(l_sum_sq); free(l_min); free(l_max);
    free(g_sum); free(g_sum_sq); free(g_min); free(g_max);
    free(g_mean); free(g_std); free(shift); free(divisor);

    MPI_Finalize();
    return EXIT_SUCCESS;
}