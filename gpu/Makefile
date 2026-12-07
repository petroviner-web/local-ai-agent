# Build the vector-search benchmark twice: as CUDA (nvcc) and as HIP (hipcc).
# Run inside the gpu container:  docker compose --profile gpu run --rm gpu make

# GTX 1650 = Turing = compute capability 7.5
CUDA_ARCH ?= sm_75
BUILD := build

all: $(BUILD)/similarity_cuda $(BUILD)/similarity_hip

$(BUILD):
	mkdir -p $(BUILD)

# 1. The original CUDA program, compiled by NVIDIA's compiler.
$(BUILD)/similarity_cuda: src/similarity.cu src/common.h | $(BUILD)
	nvcc -O3 -arch=$(CUDA_ARCH) -o $@ src/similarity.cu

# 2. Automatic translation CUDA -> HIP. Kept as a separate file to show what the tool does by itself.
hipify: src/similarity.cu
	hipify-perl src/similarity.cu > src/similarity.hipified.cpp
	@echo "raw hipify output written to src/similarity.hipified.cpp"

# 3. The HIP program (hipify output + manual fixes for portability), compiled by hipcc.
#    With HIP_PLATFORM=nvidia, hipcc calls nvcc under the hood; on an AMD machine the
#    same source would be compiled by clang for the AMD GPU.
$(BUILD)/similarity_hip: src/similarity.hip.cpp src/common.h | $(BUILD)
	HIP_PLATFORM=nvidia hipcc -O3 -arch=$(CUDA_ARCH) -o $@ src/similarity.hip.cpp

clean:
	rm -rf $(BUILD)

.PHONY: all hipify clean
