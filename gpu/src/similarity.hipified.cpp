#include "hip/hip_runtime.h"
// Vector search on the GPU (CUDA version).
//
// Problem: one question vector q (1024 numbers) against N document vectors.
// All vectors are normalised to length 1, so cosine similarity = dot product:
//     score[i] = sum over k of docs[i][k] * q[k]
// Then we keep the k best scores (top-k). This is exactly what Qdrant does for
// our RAG search, done here by hand to learn how a GPU does it.
//
// Two kernels, to show what matters on a GPU:
//   scores_naive  one thread per document          -> uncoalesced memory reads
//   scores_warp   one warp (32 threads) per document -> coalesced reads + shared memory + shuffle reduction
//
// Build: nvcc -O3 -arch=sm_75 similarity.cu -o similarity_cuda

#include <hip/hip_runtime.h>

#include "common.h"

#define CHECK(call)                                                                     \
    do {                                                                                \
        hipError_t err_ = (call);                                                      \
        if (err_ != hipSuccess) {                                                      \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

constexpr int WARP = 32;  // NVIDIA warp size. (AMD GPUs use wavefronts of 64: see the HIP version.)

// Kernel 1: one thread per document vector.
// Thread i walks along row i. Neighbouring threads read addresses d floats (4 KB) apart,
// so one memory transaction serves only one thread: slow, "uncoalesced" access.
__global__ void scores_naive(const float* __restrict__ docs, const float* __restrict__ query,
                             float* __restrict__ scores, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = docs + static_cast<size_t>(i) * d;
    float s = 0.f;
    for (int k = 0; k < d; ++k) s += row[k] * query[k];
    scores[i] = s;
}

// Kernel 2: one warp per document vector.
// - The query is copied once per block into shared memory (fast on-chip memory).
// - The 32 lanes of a warp read 32 neighbouring floats of the same row at once:
//   one wide memory transaction, "coalesced" access.
// - Each lane holds a partial sum; __shfl_down_sync adds them register-to-register
//   in 5 steps (16, 8, 4, 2, 1) without touching memory.
__global__ void scores_warp(const float* __restrict__ docs, const float* __restrict__ query,
                            float* __restrict__ scores, int n, int d) {
    extern __shared__ float q[];
    for (int k = threadIdx.x; k < d; k += blockDim.x) q[k] = query[k];
    __syncthreads();

    int row_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    int lane = threadIdx.x % WARP;
    if (row_id >= n) return;  // the whole warp leaves together, so the shuffle below stays safe

    const float* row = docs + static_cast<size_t>(row_id) * d;
    float s = 0.f;
    for (int k = lane; k < d; k += WARP) s += row[k] * q[k];
    for (int offset = WARP / 2; offset > 0; offset /= 2) s += __shfl_down_sync(0xffffffffu, s, offset);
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
    std::printf("[CUDA] device: %s (compute %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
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
                                  : static_cast<int>((static_cast<long long>(n) * WARP + threads - 1) / threads);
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

    hipFree(d_docs); hipFree(d_query); hipFree(d_scores);
    return 0;
}
