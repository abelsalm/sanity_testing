UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

# The C++ compiler is CXX, from the command line or the environment (default: g++).
# `make CC=...`, which earlier versions took, still works.
ifeq ($(origin CC),command line)
    CXX := $(CC)
endif

ifeq ($(UNAME_S),Darwin)
    # Apple's clang (installed as g++/c++) does not support -fopenmp, so we
    # need a real GCC. Install one with `brew install gcc`, or name your own
    # compiler, e.g. `make CXX=g++-mp-13` for MacPorts.
    ifeq ($(origin CXX),default)
        GCC_PREFIX := $(shell brew --prefix gcc 2>/dev/null)
        ifeq ($(GCC_PREFIX),)
            $(error GCC not found. Install it with: brew install gcc)
        endif
        CXX := $(lastword $(sort $(wildcard $(GCC_PREFIX)/bin/g++-*)))
        ifeq ($(CXX),)
            $(error No g++-* binary found under $(GCC_PREFIX)/bin. Install GCC with: brew install gcc)
        endif
    endif
    ifeq ($(UNAME_M),arm64)
        ARCH_FLAG := -mcpu=native
    else
        ARCH_FLAG := -march=native
    endif
else
    ARCH_FLAG := -march=native
endif

# CPPFLAGS, CXXFLAGS and LDFLAGS from the command line or the environment come after Sanity's own flags, so
# they add to them and, where the two conflict, replace them (a packager's -march replaces ARCH_FLAG).
SANITY_CXXFLAGS = -I. -std=c++17 -O3 $(ARCH_FLAG) -flto=auto -fopenmp -fno-math-errno $(CPPFLAGS) $(CXXFLAGS)
LDLIBS = -lz
BINDIR := ../bin
# `make install` copies the programs to $(PREFIX)/bin.
PREFIX ?= /usr/local
PROGRAMS := Sanity Sanity_distance Sanity_gene_correlation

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
    CUDA_LIBDIR ?= $(CUDA_HOME)/lib64
    GPU_OBJS := batch_fit.o
    GPU_LIBS := -L$(CUDA_LIBDIR) -lcudart_static -ldl -lrt -lpthread
    # Without fused multiply-adds the kernels round every operation as written (see gpu/batch_fit.cu).
    # The CPU build may still fuse some (g++ does with -march=native), so the two can differ in the last bit.
    NVCCFLAGS = -I. -std=c++17 -O3 -arch=$(CUDA_ARCH) -Wno-deprecated-gpu-targets --fmad=false -ccbin $(CXX) -Xcompiler -fno-math-errno
else
    GPU_OBJS := batch_fit_stub.o
    GPU_LIBS :=
endif

IO := helpers/io
MATH := helpers/math

SANITY_OBJS := sanity_main.o sanity_options.o sanity_input.o sanity_output.o gene_fit.o fit_frac.o \
    read_input_files.o gene_sorted_entries.o dense_row_reader.o npy_writer.o FukushimaLambertW.o sanity_gpu.o $(GPU_OBJS)

all: $(PROGRAMS)

Sanity: $(SANITY_OBJS) | $(BINDIR)
	$(CXX) $(SANITY_CXXFLAGS) -o $(BINDIR)/Sanity $(SANITY_OBJS) $(LDFLAGS) $(LDLIBS) $(GPU_LIBS)

$(BINDIR):
	mkdir -p $(BINDIR)

sanity_main.o: sanity_main.cpp gene_fit.hpp logging.hpp sanity_gpu.hpp sanity_options.hpp sanity_input.hpp sanity_output.hpp Version.h $(IO)/read_input_files.hpp $(IO)/dense_row_reader.hpp $(IO)/writer.hpp $(IO)/npy_writer.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c sanity_main.cpp

sanity_options.o: sanity_options.cpp sanity_options.hpp gene_fit.hpp logging.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c sanity_options.cpp

sanity_input.o: sanity_input.cpp sanity_input.hpp sanity_options.hpp gene_fit.hpp logging.hpp $(IO)/read_input_files.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c sanity_input.cpp

sanity_output.o: sanity_output.cpp sanity_output.hpp sanity_options.hpp gene_fit.hpp logging.hpp Version.h $(IO)/writer.hpp $(IO)/npy_writer.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c sanity_output.cpp

gene_fit.o: gene_fit.cpp gene_fit.hpp fit_formulae.hpp fit_frac.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c gene_fit.cpp

sanity_gpu.o: sanity_gpu.cpp sanity_gpu.hpp gene_fit.hpp logging.hpp sanity_input.hpp sanity_options.hpp sanity_output.hpp gpu/batch_fit.hpp $(IO)/dense_row_reader.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c sanity_gpu.cpp

batch_fit.o: gpu/batch_fit.cu gpu/batch_fit.hpp gene_fit.hpp fit_formulae.hpp
	$(NVCC) $(NVCCFLAGS) -c gpu/batch_fit.cu -o batch_fit.o

batch_fit_stub.o: gpu/batch_fit_stub.cpp gpu/batch_fit.hpp gene_fit.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c gpu/batch_fit_stub.cpp

fit_frac.o: fit_frac.cpp fit_frac.hpp fit_formulae.hpp $(MATH)/FukushimaLambertW.h
	$(CXX) $(SANITY_CXXFLAGS) -c fit_frac.cpp

dense_row_reader.o: $(IO)/dense_row_reader.cpp $(IO)/dense_row_reader.hpp $(IO)/read_input_files.hpp $(IO)/gene_sorted_entries.hpp $(IO)/parse_double.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c $(IO)/dense_row_reader.cpp

gene_sorted_entries.o: $(IO)/gene_sorted_entries.cpp $(IO)/gene_sorted_entries.hpp $(IO)/read_input_files.hpp $(IO)/parse_double.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c $(IO)/gene_sorted_entries.cpp

npy_writer.o: $(IO)/npy_writer.cpp $(IO)/npy_writer.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c $(IO)/npy_writer.cpp

read_input_files.o: $(IO)/read_input_files.cpp $(IO)/read_input_files.hpp $(IO)/fast_mtx_reader.hpp $(IO)/gene_sorted_entries.hpp $(IO)/parse_double.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c $(IO)/read_input_files.cpp

FukushimaLambertW.o: $(MATH)/FukushimaLambertW.cc $(MATH)/FukushimaLambertW.h
	$(CXX) $(SANITY_CXXFLAGS) -c $(MATH)/FukushimaLambertW.cc

digamma_trigamma.o: $(MATH)/digamma_trigamma.cpp $(MATH)/digamma_trigamma.hpp
	$(CXX) $(SANITY_CXXFLAGS) -c $(MATH)/digamma_trigamma.cpp

Sanity_distance: sanity_distance.o | $(BINDIR)
	$(CXX) $(SANITY_CXXFLAGS) -o $(BINDIR)/Sanity_distance sanity_distance.o $(LDFLAGS)

sanity_distance.o: sanity_distance.cpp Version.h
	$(CXX) $(SANITY_CXXFLAGS) -c sanity_distance.cpp

Sanity_gene_correlation:  sanity_gene_correlation.o | $(BINDIR)
	$(CXX) $(SANITY_CXXFLAGS) -o $(BINDIR)/Sanity_gene_correlation sanity_gene_correlation.o $(LDFLAGS)

sanity_gene_correlation.o: sanity_gene_correlation.cpp Version.h
	$(CXX) $(SANITY_CXXFLAGS) -c sanity_gene_correlation.cpp

install: all
	install -d $(DESTDIR)$(PREFIX)/bin
	install -m 755 $(addprefix $(BINDIR)/,$(PROGRAMS)) $(DESTDIR)$(PREFIX)/bin

.PHONY: all install clean

clean:
	rm -f *.o
	rm -f $(BINDIR)/Sanity $(BINDIR)/Sanity_distance $(BINDIR)/Sanity_gene_correlation
