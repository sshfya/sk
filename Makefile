ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc

.PHONY: all wave_mpi_cuda
all: wave_mpi_cuda

wave_mpi_cuda:
	OMPI_CC=gcc $(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin="$(HOST_COMP)" wave_mpi_cuda.cu -lstdc++ -lm -o $@
