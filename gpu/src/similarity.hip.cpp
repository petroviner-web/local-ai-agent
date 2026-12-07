// Vector search on the GPU (HIP version).
//
// Made in two steps from similarity.cu:
//   1. AUTOMATIC: `hipify-perl similarity.cu` -> similarity.hipified.cpp
//      It renamed the runtime API: cudaMalloc -> hipMalloc, cudaMemcpy -> hipMemcpy,
//      cudaEvent_t -> hipEvent_t, cudaDeviceProp -> hipDeviceProp_t, cuda_runtime.h -> hip/hip_runtime.h ...
//      Kernel code and <<<grid, block>>> launches stay as they are: HIP accepts the same syntax.
//   2. MANUAL (this file): what a text-replacing tool cannot know.
//      The CUDA version hard-codes WARP = 32. NVIDIA GPUs run threads in warps of 32, but AMD GPUs
//      run them in "wavefronts" of 64 (CDNA, e.g. Instinct MI300) or 32/64 (RDNA, Radeon). Code that
//      assumes 32 compiles fine on AMD and then silently computes wrong results. Fixes, marked [PORT]:
//        - warp size read at run time: `warpSize` in kernels, `prop.warpSize` on the host
//        - the shuffle mask must cover all lanes: 32 bits on NVIDIA, 64 bits on AMD
//
// Build on NVIDIA: HIP_PLATFORM=nvidia hipcc -O3 -arch=sm_75 similarity.hip.cpp -o similarity_hip
//   (hipcc hands the file to nvcc; HIP calls become CUDA calls through thin inline wrappers)
// Build on AMD:    hipcc -O3 --offload-arch=gfx942 similarity.hip.cpp -o similarity_hip
//   (not tested here: no AMD GPU in this machine)

#include <hip/hip_runtime.h>

#include "common.h"

#define CHECK(call)                                                                       \
    do {                                                                                  \
        hipError_t err_ = (call);                                                         \
        if (err_ != hipSuccess) {                                                         \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// [PORT] "all lanes" mask for the *_sync shuffles: 64-bit on AMD, 32-bit on NVIDIA.
#if defined(__HIP_PLATFORM_AMD__)
#define FULL_MASK 0xffffffffffffffffull
#else
#define FULL_MASK 0xffffffffu
#endif

// Kernel 1: one thread per document vector (uncoalesced reads). Unchanged by the port.
__global__ void scores_naive(const float* __restrict__ docs, const float* __restrict__ query,
                             float* __restrict__ scores, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = docs + static_cast<size_t>(i) * d;
    float s = 0.f;
    for (int k = 0; k < d; ++k) s += row[k] * query[k];
    scores[i] = s;
}

// Kernel 2: one warp/wavefront per document vector (coalesced reads, shared memory, shuffles).
__global__ void scores_warp(const float* __restrict__ docs, const float* __restrict__ query,
                            float* __restrict__ scores, int n, int d) {
    extern __shared__ float q[];
    for (int k = threadIdx.x; k < d; k += blockDim.x) q[k] = query[k];
    __syncthreads();

    const int w = warpSize;                                    // [PORT] 32 on NVIDIA, 32 or 64 on AMD
    int row_id = (blockIdx.x * blockDim.x + threadIdx.x) / w;
    int lane = threadIdx.x % w;
    if (row_id >= n) return;

    const float* row = docs + static_cast<size_t>(row_id) * d;
    float s = 0.f;
    for (int k = lane; k < d; k += w) s += row[k] * q[k];
    for (int offset = w / 2; offset > 0; offset /= 2) s += __shfl_down_sync(FULL_MASK, s, offset);  // [PORT]
    if (lane == 0) scores[row_id] = s;
}

struct Result { const char* name; double kernel_ms, query_ms; bool same_topk; float max_diff; };

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    Matrix docs = args.data.empty() ? synthetic(args.synthetic_n, 1024, 42) : load_matrix(args.data);
    Matrix queries = args.queries.empty() ? make_queries(docs, args.query_count, 7) : load_matrix(args.queries);
    std::vector<std::string> labels = args.labels.empty() ? std::vector<std::string>() : load_labels(args.labels);
    const int n = docs.n, d = docs.d, k = args.k;

    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    const int warp = prop.warpSize;                            // [PORT] instead of the constant 32
    std::printf("[HIP] device: %s (%d compute units, warp size %d)\n", prop.name, prop.multiProcessorCount, warp);
    std::printf("documents: %d x %d (%.1f MB), queries: %d, top-%d, repeat %d\n\n",
                n, d, docs.bytes() / 1e6, queries.n, k, args.repeat);

    // --- CPU reference --------------------------------------------------------------
    std::vector<float> cpu(n);
    std::vector<std::vector<int>> cpu_top(queries.n);
    std::vector<std::vector<float>> cpu_scores_all(queries.n, std::vector<float>(n));
    double t0 = now_ms();
    for (int r = 0; r < args.repeat; ++r)
        for (int qi = 0; qi < queries.n; ++qi) {
            cpu_scores(docs, queries.row(qi), cpu.data());
            cpu_top[qi] = top_k(cpu.data(), n, k);
            if (r == 0) cpu_scores_all[qi] = cpu;
        }
    double cpu_ms = (now_ms() - t0) / (args.repeat * queries.n);

    // --- GPU: the documents are uploaded once and stay in GPU memory, like an index --
    float *d_docs, *d_query, *d_scores;
    CHECK(hipMalloc(&d_docs, docs.bytes()));
    CHECK(hipMalloc(&d_query, d * sizeof(float)));
    CHECK(hipMalloc(&d_scores, n * sizeof(float)));
    double up0 = now_ms();
    CHECK(hipMemcpy(d_docs, docs.v.data(), docs.bytes(), hipMemcpyHostToDevice));
    double upload_ms = now_ms() - up0;

    hipEvent_t ev_start, ev_stop;
    CHECK(hipEventCreate(&ev_start));
    CHECK(hipEventCreate(&ev_stop));

    std::vector<Result> results;
    std::vector<float> gpu(n);
    for (int variant = 0; variant < 2; ++variant) {
        const char* name = variant == 0 ? "GPU naive (thread/row)" : "GPU warp (warp/row)";
        int threads = 256;
        int blocks = variant == 0 ? (n + threads - 1) / threads
                                  : static_cast<int>((static_cast<long long>(n) * warp + threads - 1) / threads);
        size_t shared = variant == 0 ? 0 : d * sizeof(float);

        auto launch = [&]() {
            if (variant == 0) scores_naive<<<blocks, threads>>>(d_docs, d_query, d_scores, n, d);
            else scores_warp<<<blocks, threads, shared>>>(d_docs, d_query, d_scores, n, d);
        };

        CHECK(hipMemcpy(d_query, queries.row(0), d * sizeof(float), hipMemcpyHostToDevice));
        launch();                                   // warm-up: first launch pays one-time costs
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());

        double kernel_total = 0, query_total = 0;
        bool same = true;
        float max_diff = 0.f;
        for (int r = 0; r < args.repeat; ++r)
            for (int qi = 0; qi < queries.n; ++qi) {
                double q0 = now_ms();
                CHECK(hipMemcpy(d_query, queries.row(qi), d * sizeof(float), hipMemcpyHostToDevice));
                CHECK(hipEventRecord(ev_start));
                launch();
                CHECK(hipEventRecord(ev_stop));
                CHECK(hipMemcpy(gpu.data(), d_scores, n * sizeof(float), hipMemcpyDeviceToHost));
                std::vector<int> top = top_k(gpu.data(), n, k);
                query_total += now_ms() - q0;
                float ms;
                CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
                kernel_total += ms;
                if (r == 0) {
                    same = same && top == cpu_top[qi];
                    for (int i = 0; i < n; ++i) max_diff = std::max(max_diff, std::fabs(gpu[i] - cpu_scores_all[qi][i]));
                }
            }
        int runs = args.repeat * queries.n;
        results.push_back({name, kernel_total / runs, query_total / runs, same, max_diff});
    }

    std::printf("%-24s %12s %14s %10s %10s\n", "method", "compute ms", "per query ms", "same top", "max diff");
    std::printf("%-24s %12.3f %14.3f %10s %10s\n", "CPU (1 core)", cpu_ms, cpu_ms, "-", "-");
    for (const Result& r : results)
        std::printf("%-24s %12.3f %14.3f %10s %10.1e\n", r.name, r.kernel_ms, r.query_ms, r.same_topk ? "yes" : "NO", r.max_diff);
    std::printf("\none-time upload of the documents to the GPU: %.1f ms\n", upload_ms);
    std::printf("speed-up of the warp kernel vs CPU: %.1fx (compute), %.1fx (whole query)\n",
                cpu_ms / results[1].kernel_ms, cpu_ms / results[1].query_ms);

    if (!labels.empty()) {
        std::printf("\ntop-%d for the first query:\n", k);
        for (int idx : cpu_top[0]) std::printf("  %.3f  %s\n", cpu_scores_all[0][idx], labels[idx].c_str());
    }

    CHECK(hipFree(d_docs)); CHECK(hipFree(d_query)); CHECK(hipFree(d_scores));
    return 0;
}
