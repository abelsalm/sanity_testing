UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
    # Apple's clang (installed as g++/c++) does not support -fopenmp, so we
    # need a real GCC. Install one with `brew install gcc`, or pass your own
    # compiler on the command line, e.g. `make CC=g++-mp-13` for MacPorts.
    ifneq ($(origin CC),command line)
        GCC_PREFIX := $(shell brew --prefix gcc 2>/dev/null)
        ifeq ($(GCC_PREFIX),)
            $(error GCC not found. Install it with: brew install gcc)
        endif
        CC := $(lastword $(sort $(wildcard $(GCC_PREFIX)/bin/g++-*)))
        ifeq ($(CC),)
            $(error No g++-* binary found under $(GCC_PREFIX)/bin. Install GCC with: brew install gcc)
        endif
    endif
    ifeq ($(UNAME_M),arm64)
        ARCH_FLAG := -mcpu=native
    else
        ARCH_FLAG := -march=native
    endif
else
    CC=g++
    ARCH_FLAG := -march=native
endif

CFLAGS= -I. -std=c++17 -O3 $(ARCH_FLAG) -flto=auto -fopenmp -fno-math-errno
LDFLAGS= -lz
BINDIR := ../bin

# GPU support (see sanity_gpu.hpp) is built when nvcc is found, unless `make GPU=0`. Without it,
# gpu/batch_fit_stub.cpp stands in and every fit runs on the CPU.
# CUDA_ARCH chooses the GPU architectures the binary has code for: all-major covers every major architecture of
# this CUDA version, plus code that the driver compiles for newer GPUs; `make CUDA_ARCH=native` builds only for
# the GPUs of this machine, which compiles faster. The CUDA runtime is linked statically, so the binary needs only
# the NVIDIA driver at run time, and runs on the CPU where there is none.
NVCC ?= $(shell command -v nvcc 2>/dev/null)
GPU ?= $(if $(NVCC),1,0)
CUDA_ARCH ?= all-major
ifeq ($(GPU),1)
    CUDA_HOME ?= $(abspath $(dir $(NVCC))..)
    GPU_OBJS := batch_fit.o
    GPU_LIBS := -L$(CUDA_HOME)/lib64 -lcudart_static -ldl -lrt -lpthread
    # Without fused multiply-adds the kernels round every operation as written (see gpu/batch_fit.cu).
    # The CPU build may still fuse some (g++ does with -march=native), so the two can differ in the last bit.
    NVCCFLAGS = -I. -std=c++17 -O3 -arch=$(CUDA_ARCH) -Wno-deprecated-gpu-targets --fmad=false -ccbin $(CC) -Xcompiler -fno-math-errno
else
    GPU_OBJS := batch_fit_stub.o
    GPU_LIBS :=
endif

IO := helpers/io
MATH := helpers/math

SANITY_OBJS := sanity_main.o sanity_options.o sanity_input.o sanity_output.o gene_fit.o fit_frac.o \
    read_input_files.o gene_sorted_entries.o dense_row_reader.o npy_writer.o FukushimaLambertW.o sanity_gpu.o $(GPU_OBJS)

Sanity: $(SANITY_OBJS) | $(BINDIR)
	$(CC) $(CFLAGS) -o $(BINDIR)/Sanity $(SANITY_OBJS) $(LDFLAGS) $(GPU_LIBS)

$(BINDIR):
	mkdir -p $(BINDIR)

sanity_main.o: sanity_main.cpp gene_fit.hpp logging.hpp sanity_gpu.hpp sanity_options.hpp sanity_input.hpp sanity_output.hpp Version.h $(IO)/read_input_files.hpp $(IO)/dense_row_reader.hpp $(IO)/writer.hpp $(IO)/npy_writer.hpp
	$(CC) $(CFLAGS) -c sanity_main.cpp

sanity_options.o: sanity_options.cpp sanity_options.hpp gene_fit.hpp logging.hpp
	$(CC) $(CFLAGS) -c sanity_options.cpp

sanity_input.o: sanity_input.cpp sanity_input.hpp sanity_options.hpp gene_fit.hpp logging.hpp $(IO)/read_input_files.hpp
	$(CC) $(CFLAGS) -c sanity_input.cpp

sanity_output.o: sanity_output.cpp sanity_output.hpp sanity_options.hpp gene_fit.hpp logging.hpp Version.h $(IO)/writer.hpp $(IO)/npy_writer.hpp
	$(CC) $(CFLAGS) -c sanity_output.cpp

gene_fit.o: gene_fit.cpp gene_fit.hpp fit_formulae.hpp fit_frac.hpp
	$(CC) $(CFLAGS) -c gene_fit.cpp

sanity_gpu.o: sanity_gpu.cpp sanity_gpu.hpp gene_fit.hpp logging.hpp sanity_input.hpp sanity_options.hpp sanity_output.hpp gpu/batch_fit.hpp $(IO)/dense_row_reader.hpp
	$(CC) $(CFLAGS) -c sanity_gpu.cpp

batch_fit.o: gpu/batch_fit.cu gpu/batch_fit.hpp gene_fit.hpp fit_formulae.hpp
	$(NVCC) $(NVCCFLAGS) -c gpu/batch_fit.cu -o batch_fit.o

batch_fit_stub.o: gpu/batch_fit_stub.cpp gpu/batch_fit.hpp gene_fit.hpp
	$(CC) $(CFLAGS) -c gpu/batch_fit_stub.cpp

fit_frac.o: fit_frac.cpp fit_frac.hpp fit_formulae.hpp $(MATH)/FukushimaLambertW.h
	$(CC) $(CFLAGS) -c fit_frac.cpp

dense_row_reader.o: $(IO)/dense_row_reader.cpp $(IO)/dense_row_reader.hpp $(IO)/read_input_files.hpp $(IO)/gene_sorted_entries.hpp
	$(CC) $(CFLAGS) -c $(IO)/dense_row_reader.cpp

gene_sorted_entries.o: $(IO)/gene_sorted_entries.cpp $(IO)/gene_sorted_entries.hpp $(IO)/read_input_files.hpp
	$(CC) $(CFLAGS) -c $(IO)/gene_sorted_entries.cpp

npy_writer.o: $(IO)/npy_writer.cpp $(IO)/npy_writer.hpp
	$(CC) $(CFLAGS) -c $(IO)/npy_writer.cpp

read_input_files.o: $(IO)/read_input_files.cpp $(IO)/read_input_files.hpp $(IO)/fast_mtx_reader.hpp $(IO)/gene_sorted_entries.hpp
	$(CC) $(CFLAGS) -c $(IO)/read_input_files.cpp

FukushimaLambertW.o: $(MATH)/FukushimaLambertW.cc $(MATH)/FukushimaLambertW.h
	$(CC) $(CFLAGS) -c $(MATH)/FukushimaLambertW.cc

digamma_trigamma.o: $(MATH)/digamma_trigamma.cpp $(MATH)/digamma_trigamma.hpp
	$(CC) $(CFLAGS) -c $(MATH)/digamma_trigamma.cpp

Sanity_distance: sanity_distance.o | $(BINDIR)
	$(CC) $(CFLAGS) -o $(BINDIR)/Sanity_distance sanity_distance.o

sanity_distance.o: sanity_distance.cpp Version.h
	$(CC) $(CFLAGS) -c sanity_distance.cpp

Sanity_gene_correlation:  sanity_gene_correlation.o | $(BINDIR)
	$(CC) $(CFLAGS) -o $(BINDIR)/Sanity_gene_correlation sanity_gene_correlation.o

sanity_gene_correlation.o: sanity_gene_correlation.cpp Version.h
	$(CC) $(CFLAGS) -c sanity_gene_correlation.cpp

.PHONY: clean

clean:
	rm -f *.o
	rm -f $(BINDIR)/Sanity $(BINDIR)/Sanity_distance $(BINDIR)/Sanity_gene_correlation
