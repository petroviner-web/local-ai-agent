// Shared, GPU-independent helpers: loading vectors, the CPU baseline, top-k, timing.
// Kept free of CUDA/HIP so the very same file is used by both versions of the program.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// N vectors of D floats, stored row after row (row-major).
struct Matrix {
    int n = 0, d = 0;
    std::vector<float> v;
    const float* row(int i) const { return v.data() + static_cast<size_t>(i) * d; }
    float* row(int i) { return v.data() + static_cast<size_t>(i) * d; }
    size_t bytes() const { return v.size() * sizeof(float); }
};

// File format written by scripts/export_vectors.py: int32 n, int32 d, then n*d float32.
inline Matrix load_matrix(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    Matrix m;
    int32_t header[2];
    f.read(reinterpret_cast<char*>(header), sizeof(header));
    m.n = header[0]; m.d = header[1];
    m.v.resize(static_cast<size_t>(m.n) * m.d);
    f.read(reinterpret_cast<char*>(m.v.data()), static_cast<std::streamsize>(m.bytes()));
    return m;
}

inline std::vector<std::string> load_labels(const std::string& path) {
    std::vector<std::string> labels;
    std::ifstream f(path);
    for (std::string line; std::getline(f, line);) labels.push_back(line);
    return labels;
}

// Scale every row to length 1. Then cosine similarity is simply the dot product.
inline void normalize_rows(Matrix& m) {
    for (int i = 0; i < m.n; ++i) {
        float* r = m.row(i);
        double s = 0;
        for (int k = 0; k < m.d; ++k) s += static_cast<double>(r[k]) * r[k];
        float inv = static_cast<float>(1.0 / std::sqrt(s > 0 ? s : 1.0));
        for (int k = 0; k < m.d; ++k) r[k] *= inv;
    }
}

// Random unit vectors, to test sizes far beyond our real knowledge base.
inline Matrix synthetic(int n, int d, uint32_t seed) {
    Matrix m; m.n = n; m.d = d; m.v.resize(static_cast<size_t>(n) * d);
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    for (auto& x : m.v) x = g(rng);
    normalize_rows(m);
    return m;
}

// Queries: real question embeddings if given, otherwise document rows plus noise.
inline Matrix make_queries(const Matrix& docs, int count, uint32_t seed) {
    Matrix q; q.n = count; q.d = docs.d; q.v.resize(static_cast<size_t>(count) * docs.d);
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.f, 0.02f);
    for (int i = 0; i < count; ++i) {
        const float* src = docs.row(static_cast<int>(rng() % docs.n));
        for (int k = 0; k < docs.d; ++k) q.row(i)[k] = src[k] + noise(rng);
    }
    normalize_rows(q);
    return q;
}

// The reference answer: plain loops on one CPU core (the compiler vectorises them with -O3).
inline void cpu_scores(const Matrix& docs, const float* query, float* out) {
    for (int i = 0; i < docs.n; ++i) {
        const float* r = docs.row(i);
        float s = 0.f;
        for (int k = 0; k < docs.d; ++k) s += r[k] * query[k];
        out[i] = s;
    }
}

// Indices of the k highest scores, best first. partial_sort only sorts the first k.
inline std::vector<int> top_k(const float* scores, int n, int k) {
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    k = std::min(k, n);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [scores](int a, int b) { return scores[a] > scores[b]; });
    idx.resize(k);
    return idx;
}

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Args {
    std::string data, queries, labels;
    int synthetic_n = 0, k = 5, repeat = 20, query_count = 16;
};

inline Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", s.c_str()); std::exit(1); } return argv[++i]; };
        if (s == "--data") a.data = next();
        else if (s == "--queries") a.queries = next();
        else if (s == "--labels") a.labels = next();
        else if (s == "--synthetic") a.synthetic_n = std::atoi(next().c_str());
        else if (s == "--k") a.k = std::atoi(next().c_str());
        else if (s == "--repeat") a.repeat = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown option %s\n", s.c_str()); std::exit(1); }
    }
    if (a.data.empty() && a.synthetic_n <= 0) {
        std::fprintf(stderr, "usage: --data vectors.f32 [--queries q.f32] [--labels labels.txt] | --synthetic N  [--k 5] [--repeat 20]\n");
        std::exit(1);
    }
    return a;
}
