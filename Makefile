NVCC ?= nvcc
CUDA_ARCH ?= native

_ice_score.so: ice_score.cu
	$(NVCC) $(NVCCFLAGS) -O3 -arch=$(CUDA_ARCH) --shared -Xcompiler=-fPIC $< -o $@
