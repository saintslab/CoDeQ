NVCC ?= nvcc
CUDA_ARCH ?= 80
OUT := build
FLAGS := -O3 -std=c++17 --cudart shared -lineinfo -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) -Xcompiler=-fPIC,-fno-strict-aliasing,-fvisibility=hidden -Xlinker=-Bsymbolic
HEADERS := $(shell find native -type f \( -name '*.cuh' -o -name '*.h' -o -name '*.hpp' -o -name '*.cu' \))
LIBS := $(addprefix $(OUT)/lib,bridge.so dense.so sparse.so marlin.so flash.so spinfer.so)
LDLIBS_bridge := -ldl -lcublasLt -lcusparse
LDLIBS_dense := -lcublasLt
LDLIBS_sparse := -lcusparse
CONFIG_CHANGED := $(shell { printf '%s\n' '$(NVCC)' '$(FLAGS)'; $(NVCC) --version 2>/dev/null; } | cmp -s - $(OUT)/.config || echo yes)
ifneq ($(CONFIG_CHANGED),)
.PHONY: $(LIBS)
endif
.PHONY: all clean FORCE
all: $(LIBS)
$(OUT):
	mkdir -p $@
$(OUT)/.config: FORCE | $(OUT)
	@{ printf '%s\n' '$(NVCC)' '$(FLAGS)'; $(NVCC) --version; } > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp
$(LIBS): $(OUT)/lib%.so: native/%.cu $(HEADERS) Makefile $(OUT)/.config | $(OUT)
	$(NVCC) $(FLAGS) -shared $< $(LDLIBS_$*) -o $@
clean:
	rm -rf $(OUT)
