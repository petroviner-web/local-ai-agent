# GPU vector search: CUDA → HIP (ROCm)

A hand-written GPU kernel for the core of the agent's RAG search: the cosine similarity of
one query embedding against every document embedding, then the top-5. First written in
CUDA, then ported to **HIP** (AMD ROCm) with `hipify` plus manual portability fixes, and
benchmarked against a CPU baseline.

This is a learning module, built for the AMD ROCm Certified Associate course. The agent
itself still searches with Qdrant.

```
score[i] = Σ_k docs[i][k] · query[k]      (unit vectors, so this is cosine similarity)
```

## Two kernels

| kernel | idea | memory access |
|---|---|---|
| `scores_naive` | one thread per document | neighbouring threads read addresses 4 KB apart: **uncoalesced** |
| `scores_warp` | one warp per document | neighbouring threads read neighbouring floats: **coalesced** |

The warp kernel also copies the query into **shared memory** once per block. It sums the
per-thread partial results with a **warp-shuffle reduction** (`__shfl_down_sync`), register
to register, without touching memory.

## Porting CUDA → HIP

| file | what it is |
|---|---|
| [`src/similarity.cu`](src/similarity.cu) | the original CUDA program |
| [`src/similarity.hipified.cpp`](src/similarity.hipified.cpp) | raw `hipify-perl` output, kept to show what the tool does by itself |
| [`src/similarity.hip.cpp`](src/similarity.hip.cpp) | the HIP program: hipify output + manual fixes, marked `[PORT]` |

**Automatic (hipify):** `cuda_runtime.h` → `hip/hip_runtime.h`, `cudaMalloc/Memcpy/Free` →
`hipMalloc/...`, `cudaEvent_t` → `hipEvent_t`, and so on. Kernels and `<<<grid, block>>>`
launches stay as they are.

**Manual (what hipify cannot see):** the CUDA code assumed a 32-thread warp. AMD CDNA GPUs
(e.g. Instinct MI300) run 64-thread **wavefronts**, and RDNA GPUs run 32 or 64. Code that
hard-codes 32 compiles fine on AMD and then quietly computes wrong results. The fixes:

- the warp size is read at run time: `warpSize` in kernels, `prop.warpSize` on the host;
- the full-lane shuffle mask is 64-bit on AMD (`#if defined(__HIP_PLATFORM_AMD__)`).

## Results

GTX 1650, inside Docker, 1024-dim vectors, top-5. "Query" = upload the query, run the
kernel, copy the scores back, take the top-5 on the CPU.

**100,000 vectors (410 MB, synthetic)**

| method | kernel | whole query | speed-up |
|---|---|---|---|
| CPU (1 core) | 89.9 ms | 89.9 ms | 1× |
| GPU naive | 13.3 ms | 14.0 ms | 6.4× |
| GPU warp (CUDA) | **3.51 ms** | 4.44 ms | **25.7×** |
| GPU warp (HIP) | **3.50 ms** | 4.42 ms | **26.7×** |

**Real data:** 387 chunks of the agent's knowledge base and 4 real questions (bge-m3
embeddings). The top-5 matches Qdrant's. In every run the GPU top-5 is identical to the
CPU's, and scores differ by at most ~6·10⁻⁷ (float rounding).

What the numbers show:

1. **HIP costs nothing on NVIDIA.** On the NVIDIA platform HIP calls are thin wrappers over CUDA, so
   both builds run at the same speed.
2. **Memory access decides speed.** The warp kernel does the same arithmetic as the naive one
   but is ~4× faster, only because its reads are coalesced.
3. **The kernel is memory-bound.** It reads 410 MB in 3.5 ms, ~117 GB/s, close to the GTX
   1650's peak of ~128 GB/s. The naive kernel reaches ~31 GB/s.
4. **The GPU only pays off with enough work.** On 387 vectors the kernel is 16× faster, but
   the whole query is only ~2× faster, because transfers and the launch take longer than the
   computation itself.

> **Tested on NVIDIA only.** The HIP build ran on an NVIDIA GTX 1650 through HIP's NVIDIA
> backend. The same source is written to compile for AMD GPUs
> (`hipcc --offload-arch=gfx942 ...`), but it has not been run on AMD hardware.

## Environment notes

- **Version matching:** HIP 7.2 wraps CUDA functions that only exist from CUDA 12.8
  (`cudaMemcpyBatchAsync`). This machine has CUDA 12.6, so the image uses **HIP from ROCm 6.4**,
  pinned in the [`Dockerfile`](Dockerfile).
- **Minimal install:** the documented `hip-runtime-nvidia` package would pull a whole CUDA
  13.5 toolkit (~4.5 GB). On NVIDIA, HIP only needs its headers and `hipcc`, so the
  Dockerfile unpacks just 4 small packages (`apt-get download` + `dpkg -x`, ~24 MB).

## Run it

```powershell
docker compose --profile gpu build gpu
docker compose --profile gpu run --rm gpu make                 # builds the CUDA and HIP versions
docker compose --profile gpu run --rm gpu make hipify          # re-runs hipify-perl
docker compose --profile gpu run --rm gpu ./build/similarity_hip --synthetic 100000
docker compose --profile gpu run --rm gpu python3 scripts/export_vectors.py /data   # real vectors from Qdrant
docker compose --profile gpu run --rm gpu ./build/similarity_hip --data /data/vectors.f32 --queries /data/queries.f32 --labels /data/labels.txt
```

`--profile gpu` keeps this container out of a plain `docker compose up`.

A longer write-up in Serbian is in [`docs/sr/05-hip-gpu-pretraga.md`](../docs/sr/05-hip-gpu-pretraga.md).

## Next steps

- Batch several queries into one matrix multiplication (hipBLAS / cuBLAS).
- Store vectors in FP16 to halve the memory traffic.
- Run the top-k on the GPU, so the full score array is not copied back.
