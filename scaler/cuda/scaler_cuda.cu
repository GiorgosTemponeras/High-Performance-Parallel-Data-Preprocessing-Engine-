#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <time.h>
#include <cuda_runtime.h>


#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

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

#define THREADS 256  
#define TILE    1024  

__global__ void partial_stats_kernel(
    const double * __restrict__ data,   
    long long rows, int D,
    double *partial_sum,    
    double *partial_sum_sq,
    double *partial_min,
    double *partial_max,
    int num_tiles)
{
    int col  = blockIdx.x;               
    int tile = blockIdx.y;               
    int tid  = threadIdx.x;

    long long row_start = (long long)tile * TILE;
    long long row_end   = min(row_start + TILE, rows);

    double t_sum    = 0.0;
    double t_sum_sq = 0.0;
    double t_min    =  DBL_MAX;
    double t_max    = -DBL_MAX;

    for (long long r = row_start + tid; r < row_end; r += THREADS) {
        double v = data[r * D + col];
        t_sum    += v;
        t_sum_sq += v * v;
        t_min = fmin(t_min, v);
        t_max = fmax(t_max, v);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        t_sum    += __shfl_down_sync(0xFFFFFFFF, t_sum,    offset);
        t_sum_sq += __shfl_down_sync(0xFFFFFFFF, t_sum_sq, offset);
        t_min = fmin(t_min, __shfl_down_sync(0xFFFFFFFF, t_min, offset));
        t_max = fmax(t_max, __shfl_down_sync(0xFFFFFFFF, t_max, offset));
    }

    __shared__ double s_sum[THREADS / 32];
    __shared__ double s_sum_sq[THREADS / 32];
    __shared__ double s_min[THREADS / 32];
    __shared__ double s_max[THREADS / 32];

    int lane  = tid % 32;
    int warpid = tid / 32;

    if (lane == 0) {
        s_sum[warpid]    = t_sum;
        s_sum_sq[warpid] = t_sum_sq;
        s_min[warpid]    = t_min;
        s_max[warpid]    = t_max;
    }
    __syncthreads();

    if (warpid == 0) {
        int num_warps = THREADS / 32;
        t_sum    = (lane < num_warps) ? s_sum[lane]    : 0.0;
        t_sum_sq = (lane < num_warps) ? s_sum_sq[lane] : 0.0;
        t_min    = (lane < num_warps) ? s_min[lane]    :  DBL_MAX;
        t_max    = (lane < num_warps) ? s_max[lane]    : -DBL_MAX;

        for (int offset = 16; offset > 0; offset >>= 1) {
            t_sum    += __shfl_down_sync(0xFFFFFFFF, t_sum,    offset);
            t_sum_sq += __shfl_down_sync(0xFFFFFFFF, t_sum_sq, offset);
            t_min = fmin(t_min, __shfl_down_sync(0xFFFFFFFF, t_min, offset));
            t_max = fmax(t_max, __shfl_down_sync(0xFFFFFFFF, t_max, offset));
        }

        if (lane == 0) {
            int out_idx = col * num_tiles + tile;
            partial_sum[out_idx]    = t_sum;
            partial_sum_sq[out_idx] = t_sum_sq;
            partial_min[out_idx]    = t_min;
            partial_max[out_idx]    = t_max;
        }
    }
}

#define BLK_R 16
#define BLK_C 32

__global__ void scale_kernel(
    double * __restrict__ data,
    long long rows, int D,
    const double * __restrict__ param_a,
    const double * __restrict__ param_b)
{
    long long r = (long long)blockIdx.x * BLK_R + threadIdx.y;
    int       j = blockIdx.y * BLK_C + threadIdx.x;

    if (r < rows && j < D)
        data[r * D + j] = (data[r * D + j] - param_a[j]) * param_b[j];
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

    {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        printf("=== CUDA Scaler ===\n");
        printf("GPU: %s  (CC %d.%d)  MEM: %.1f GB\n",
               prop.name, prop.major, prop.minor,
               prop.totalGlobalMem / 1e9);
    }
    printf("N=%lld  D=%d  mode=%s  block_rows=%lld\n",
           N, D, mode_str, block_rows);

    size_t buf_bytes = (size_t)block_rows * D * sizeof(double);
    double *h_buf;
    CUDA_CHECK(cudaMallocHost(&h_buf, buf_bytes));  

    double *d_data;
    CUDA_CHECK(cudaMalloc(&d_data, buf_bytes));

    int num_tiles = (int)((block_rows + TILE - 1) / TILE);

    size_t part_sz = (size_t)D * num_tiles;
    double *d_psum, *d_psumsq, *d_pmin, *d_pmax;
    CUDA_CHECK(cudaMalloc(&d_psum,   part_sz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_psumsq, part_sz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pmin,   part_sz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pmax,   part_sz * sizeof(double)));

    double *h_psum   = (double *)malloc(part_sz * sizeof(double));
    double *h_psumsq = (double *)malloc(part_sz * sizeof(double));
    double *h_pmin   = (double *)malloc(part_sz * sizeof(double));
    double *h_pmax   = (double *)malloc(part_sz * sizeof(double));
    if (!h_psum || !h_psumsq || !h_pmin || !h_pmax)
        die("malloc partial stat arrays");

    double *g_sum    = (double *)calloc(D, sizeof(double));
    double *g_sum_sq = (double *)calloc(D, sizeof(double));
    double *g_min    = (double *)malloc(D * sizeof(double));
    double *g_max    = (double *)malloc(D * sizeof(double));
    if (!g_sum || !g_sum_sq || !g_min || !g_max)
        die("malloc global stat arrays");
    for (int j = 0; j < D; j++) { g_min[j] =  DBL_MAX; g_max[j] = -DBL_MAX; }

    FILE *fin = fopen(input_path, "rb");
    if (!fin) die("cannot open input file");

    double t0 = now_sec();
    long long rows_done = 0;

    while (rows_done < N) {
        long long rows_this = block_rows;
        if (rows_done + rows_this > N) rows_this = N - rows_done;
        size_t elems = (size_t)rows_this * D;

        if (fread(h_buf, sizeof(double), elems, fin) != elems)
            die("fread pass-1");

        CUDA_CHECK(cudaMemcpy(d_data, h_buf, elems * sizeof(double),
                              cudaMemcpyHostToDevice));

        int nt = (int)((rows_this + TILE - 1) / TILE);
        dim3 grid_stat(D, nt);
        dim3 block_stat(THREADS);
        partial_stats_kernel<<<grid_stat, block_stat>>>(
            d_data, rows_this, D,
            d_psum, d_psumsq, d_pmin, d_pmax, nt);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        size_t psz = (size_t)D * nt;
        CUDA_CHECK(cudaMemcpy(h_psum,   d_psum,   psz * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_psumsq, d_psumsq, psz * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pmin,   d_pmin,   psz * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pmax,   d_pmax,   psz * sizeof(double), cudaMemcpyDeviceToHost));

        for (int j = 0; j < D; j++) {
            for (int t = 0; t < nt; t++) {
                int idx = j * nt + t;
                g_sum[j]    += h_psum[idx];
                g_sum_sq[j] += h_psumsq[idx];
                if (h_pmin[idx] < g_min[j]) g_min[j] = h_pmin[idx];
                if (h_pmax[idx] > g_max[j]) g_max[j] = h_pmax[idx];
            }
        }
        rows_done += rows_this;
    }

    double *param_a = (double *)malloc(D * sizeof(double));
    double *param_b = (double *)malloc(D * sizeof(double));
    if (!param_a || !param_b) die("malloc params");

    for (int j = 0; j < D; j++) {
        double mean  = g_sum[j] / (double)N;
        double var   = g_sum_sq[j] / (double)N - mean * mean;
        if (var < 0.0) var = 0.0;
        double std_d = sqrt(var);

        if (mode_standard) {
            param_a[j] = mean;
            param_b[j] = (std_d > 0.0) ? 1.0 / std_d : 0.0;
        } else {
            double range = g_max[j] - g_min[j];
            param_a[j]   = g_min[j];
            param_b[j]   = (range > 0.0) ? 1.0 / range : 0.0;
        }
    }

    double t1 = now_sec();
    printf("Pass 1 (stats)  : %.3f s\n", t1 - t0);
    printf("  col[0] mean=%.6f  min=%.6f  max=%.6f\n",
           g_sum[0]/(double)N, g_min[0], g_max[0]);

    double *d_param_a, *d_param_b;
    CUDA_CHECK(cudaMalloc(&d_param_a, D * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_param_b, D * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_param_a, param_a, D * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_param_b, param_b, D * sizeof(double), cudaMemcpyHostToDevice));

    rewind(fin);
    FILE *fout = fopen(output_path, "wb");
    if (!fout) die("cannot open output file");

    double t2 = now_sec();
    rows_done = 0;

    while (rows_done < N) {
        long long rows_this = block_rows;
        if (rows_done + rows_this > N) rows_this = N - rows_done;
        size_t elems = (size_t)rows_this * D;

        if (fread(h_buf, sizeof(double), elems, fin) != elems)
            die("fread pass-2");

        CUDA_CHECK(cudaMemcpy(d_data, h_buf, elems * sizeof(double),
                              cudaMemcpyHostToDevice));

        dim3 block_sc(BLK_C, BLK_R);
        dim3 grid_sc((unsigned)((rows_this + BLK_R - 1) / BLK_R),
                     (unsigned)((D         + BLK_C - 1) / BLK_C));
        scale_kernel<<<grid_sc, block_sc>>>(d_data, rows_this, D, d_param_a, d_param_b);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_buf, d_data, elems * sizeof(double),
                              cudaMemcpyDeviceToHost));

        if (fwrite(h_buf, sizeof(double), elems, fout) != elems)
            die("fwrite pass-2");

        rows_done += rows_this;
    }

    double t3 = now_sec();
    printf("Pass 2 (scaling): %.3f s\n", t3 - t2);
    printf("Total time      : %.3f s\n", t3 - t0);

    fclose(fin); fclose(fout);

    cudaFreeHost(h_buf);
    cudaFree(d_data);
    cudaFree(d_psum); cudaFree(d_psumsq); cudaFree(d_pmin); cudaFree(d_pmax);
    cudaFree(d_param_a); cudaFree(d_param_b);
    free(h_psum); free(h_psumsq); free(h_pmin); free(h_pmax);
    free(g_sum); free(g_sum_sq); free(g_min); free(g_max);
    free(param_a); free(param_b);

    printf("Done.\n");
    return EXIT_SUCCESS;
}
