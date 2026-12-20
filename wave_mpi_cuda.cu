#include <cuda_runtime.h>
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

const double PI = 3.14159265358979323846;
const int THREADS = 256;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

int blocks_for(int count) {
    return (count - 1) / THREADS + 1;
}

struct Buffer {
    double* data = nullptr;
    bool on_host = false;

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void allocate(int count, bool host = false) {
        if (count == 0)
            return;
        on_host = host;
        if (host)
            check_cuda(cudaMallocHost(reinterpret_cast<void**>(&data), count * sizeof(double)), "cudaMallocHost");
        else
            check_cuda(cudaMalloc(&data, count * sizeof(double)), "cudaMalloc");
    }

    ~Buffer() {
        if (data) {
            if (on_host)
                cudaFreeHost(data);
            else
                cudaFree(data);
        }
    }
};

struct GridSize {
    int n[3];
    int pitch_x, pitch_y, points, count;

    void set_strides() {
        pitch_y = n[2] + 2;
        pitch_x = (n[1] + 2) * pitch_y;
        count = (n[0] + 2) * pitch_x;
        points = n[0] * n[1] * n[2];
    }

    __device__ int index(int i, int j, int k) const {
        return i * pitch_x + j * pitch_y + k;
    }

    __device__ void coordinates(int cell, int& i, int& j, int& k) const {
        int row = cell / n[2];
        i = row / n[1] + 1;
        j = row % n[1] + 1;
        k = cell % n[2] + 1;
    }
};

struct Boundaries {
    bool wrap_x, wrap_z, zero_y_left, zero_y_right;
};

__device__ double exact_solution(const double* sine, GridSize size, int i, int j, int k) {
    return sine[i-1] * sine[size.n[0] + j-1] * sine[size.n[0] + size.n[1] + k-1];
}

__global__ void init_kernel(double* current, GridSize size, const double* sine) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= size.points)
        return;
    int i, j, k;
    size.coordinates(cell, i, j, k);
    current[size.index(i,j,k)] = exact_solution(sine, size, i, j, k);
}

__global__ void step_kernel(const double* previous, const double* current, double* next,
                            GridSize size, Boundaries boundaries, double inv_x, double inv_y,
                            double inv_z, double factor, bool first) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= size.points)
        return;
    int i, j, k;
    size.coordinates(cell, i, j, k);
    int index = size.index(i,j,k);

    int x_left, x_right;
    if (i == 1 && boundaries.wrap_x){
        x_left = index + (size.n[0] - 1) * size.pitch_x;
    } else {
        x_left = index - size.pitch_x;
    }

    if (i == size.n[0] && boundaries.wrap_x){
        x_right = index - (size.n[0] - 1) * size.pitch_x;
    } else {
        x_right = index + size.pitch_x;
    }

    int z_left = k == 1 && boundaries.wrap_z ? index + size.n[2] - 1 : index - 1;
    int z_right = k == size.n[2] && boundaries.wrap_z ? index - size.n[2] + 1 : index + 1;
    double y_left = j == 1 && boundaries.zero_y_left ? 0.0 : current[index - size.pitch_y];
    double y_right = j == size.n[1] && boundaries.zero_y_right ? 0.0 : current[index + size.pitch_y];

    double u = current[index];
    double laplacian = (current[x_left] - 2*u + current[x_right]) * inv_x
                     + (y_left - 2*u + y_right) * inv_y
                     + (current[z_left] - 2*u + current[z_right]) * inv_z;
    next[index] = (first ? u : 2*u - previous[index]) + factor * laplacian;
}

__device__ int face_index(GridSize size, int axis, int cell, int position) {
    if (axis == 0)
        return size.index(position, cell / size.n[2] + 1, cell % size.n[2] + 1);
    if (axis == 1)
        return size.index(cell / size.n[2] + 1, position, cell % size.n[2] + 1);
    return size.index(cell / size.n[1] + 1, cell % size.n[1] + 1, position);
}

__global__ void pack_faces(const double* current, double* buffer, GridSize size,
                           int axis, int count, bool have_left, bool have_right) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= count)
        return;
    if (have_left)
        buffer[cell] = current[face_index(size, axis, cell, 1)];
    if (have_right)
        buffer[count + cell] = current[face_index(size, axis, cell, size.n[axis])];
}

__global__ void unpack_faces(double* current, const double* buffer, GridSize size,
                             int axis, int count, bool have_left, bool have_right) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= count)
        return;
    if (have_left)
        current[face_index(size, axis, cell, 0)] = buffer[cell];
    if (have_right)
        current[face_index(size, axis, cell, size.n[axis] + 1)] = buffer[count + cell];
}

__global__ void error_kernel(const double* current, GridSize size, const double* sine,
                             double time_factor, double* thread_errors) {
    unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned stride = gridDim.x * blockDim.x;
    double maximum = 0.0;
    for (unsigned cell = thread; cell < static_cast<unsigned>(size.points); cell += stride) {
        int i, j, k;
        size.coordinates(static_cast<int>(cell), i, j, k);
        double exact = exact_solution(sine, size, i, j, k) * time_factor;
        maximum = fmax(maximum, fabs(current[size.index(i,j,k)] - exact));
    }
    thread_errors[thread] = maximum;
}

void select_gpu(MPI_Comm cart) {
    int rank;
    MPI_Comm_rank(cart, &rank);

    int gpu_count;
    check_cuda(cudaGetDeviceCount(&gpu_count), "cudaGetDeviceCount");

    if (gpu_count == 0)
        throw std::runtime_error("No CUDA device is visible");

    int device = rank % gpu_count;
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
}

// Время на CPU в секундах. Существующие синхронизации завершают работу GPU.
using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

enum Metric {
    StepTime, FinalError, MaximumError, InitTime, ExchangeTime,
    GpuInit, GpuPack, GpuUnpack, GpuStep, GpuError, HostReduce,
    HostToDevice, DeviceToHost, MetricCount
};

struct SolveSystem {
    double times[MetricCount] = {};
    GridSize size;
    Boundaries boundaries;
    int n_steps, start[3], left[3], right[3], face_count[3];
    int rank, blocks, error_blocks;
    double tau, length[3], h[3], inverse_h2[3], frequency;
    MPI_Comm cart;
    Buffer layers[3], sine, device_faces, send, recv, device_errors;
    double* grid[3];
    std::vector<double> host_errors;

    SolveSystem(int grid_size, int steps, double size_x, double size_y, double size_z,
                double time_step, MPI_Comm process_grid, const int dims[3])
        : n_steps(steps), tau(time_step), length{size_x, size_y, size_z}, cart(process_grid) {
        int global[3] = {grid_size, grid_size - 1, grid_size};
        int coords[3];
        MPI_Comm_rank(cart, &rank);
        MPI_Cart_coords(cart, rank, 3, coords);
        for (int d = 0; d < 3; ++d) {
            int base = global[d] / dims[d], rest = global[d] % dims[d];
            size.n[d] = base + (coords[d] < rest);
            start[d] = coords[d] * base + std::min(coords[d], rest);
            h[d] = length[d] / grid_size;
            inverse_h2[d] = 1.0 / (h[d] * h[d]);
            MPI_Cart_shift(cart, d, 1, &left[d], &right[d]);
        }
        boundaries = {left[0] == rank, left[2] == rank, left[1] == MPI_PROC_NULL, right[1] == MPI_PROC_NULL};
        size.set_strides();
        blocks = blocks_for(size.points);
        error_blocks = std::min(blocks, 256);
        frequency = PI * std::hypot(std::hypot(2 / size_x, 1 / size_y), 2 / size_z);

        face_count[0] = boundaries.wrap_x ? 0 : size.n[1] * size.n[2];
        face_count[1] = boundaries.zero_y_left && boundaries.zero_y_right ? 0 : size.n[0] * size.n[2];
        face_count[2] = boundaries.wrap_z ? 0 : size.n[0] * size.n[1];
        int largest_face = *std::max_element(face_count, face_count + 3);
        device_faces.allocate(2 * largest_face);
        send.allocate(2 * largest_face, true);
        recv.allocate(2 * largest_face, true);
    }


    void copy(double* destination, const double* source, int count, cudaMemcpyKind direction) {
        const auto begin = Clock::now();
        check_cuda(cudaMemcpy(destination, source, count * sizeof(double), direction), "cudaMemcpy");
        check_cuda(cudaDeviceSynchronize(), "wait for cudaMemcpy");
        times[direction == cudaMemcpyHostToDevice ? HostToDevice : DeviceToHost] += seconds_since(begin);
    }

    void init() {
        for (int layer = 0; layer < 3; ++layer) {
            layers[layer].allocate(size.count);
            grid[layer] = layers[layer].data;
        }
        host_errors.resize(error_blocks * THREADS);
        device_errors.allocate(error_blocks * THREADS);

        int sine_count = size.n[0] + size.n[1] + size.n[2];
        sine.allocate(sine_count);
        std::vector<double> values(sine_count);
        int offset = 0;
        for (int d = 0; d < 3; ++d) {
            for (int i = 0; i < size.n[d]; ++i) {
                double position = (start[d] + i + (d == 1)) * h[d];
                double mode = d == 1 ? 1 : 2;
                values[offset + i] = std::sin(mode * PI * position / length[d]);
            }
            offset += size.n[d];
        }
        copy(sine.data, values.data(), sine_count, cudaMemcpyHostToDevice);

        const auto init_kernel_begin = Clock::now();
        init_kernel<<<blocks, THREADS>>>(grid[1], size, sine.data);
        check_cuda(cudaGetLastError(), "init_kernel");
        check_cuda(cudaDeviceSynchronize(), "init_kernel");
        times[GpuInit] += seconds_since(init_kernel_begin);
    }

    void exchange_faces(int axis, int count) {
        bool have_left = left[axis] != MPI_PROC_NULL;
        bool have_right = right[axis] != MPI_PROC_NULL;
        int offset = have_left ? 0 : count;
        int transfer_count = have_left && have_right ? 2 * count : count;
        int face_blocks = blocks_for(count);

        const auto pack_faces_begin = Clock::now();
        pack_faces<<<face_blocks, THREADS>>>(grid[1], device_faces.data, size, axis, count, have_left, have_right);
        check_cuda(cudaGetLastError(), "pack_faces");
        check_cuda(cudaDeviceSynchronize(), "pack_faces");
        times[GpuPack] += seconds_since(pack_faces_begin);

        copy(send.data + offset, device_faces.data + offset, transfer_count, cudaMemcpyDeviceToHost);

        const auto exchange_begin = Clock::now();
        MPI_Sendrecv(send.data, count, MPI_DOUBLE, left[axis], 2*axis,
                     recv.data + count, count, MPI_DOUBLE, right[axis], 2*axis,
                     cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(send.data + count, count, MPI_DOUBLE, right[axis], 2*axis+1,
                     recv.data, count, MPI_DOUBLE, left[axis], 2*axis+1,
                     cart, MPI_STATUS_IGNORE);
        times[ExchangeTime] += seconds_since(exchange_begin);

        copy(device_faces.data + offset, recv.data + offset, transfer_count, cudaMemcpyHostToDevice);
        const auto unpack_faces_begin = Clock::now();
        unpack_faces<<<face_blocks, THREADS>>>(grid[1], device_faces.data, size, axis, count, have_left, have_right);
        check_cuda(cudaGetLastError(), "unpack_faces");
        check_cuda(cudaDeviceSynchronize(), "unpack_faces");
        times[GpuUnpack] += seconds_since(unpack_faces_begin);

    }

    void step(bool first) {
        for (int axis = 0; axis < 3; ++axis)
            if (face_count[axis] > 0)
                exchange_faces(axis, face_count[axis]);

        double factor = (first ? 0.5 : 1) * tau * tau;
        const auto step_kernel_begin = Clock::now();
        step_kernel<<<blocks, THREADS>>>(grid[0], grid[1], grid[2], size, boundaries, inverse_h2[0], inverse_h2[1], inverse_h2[2], factor, first);
        check_cuda(cudaGetLastError(), "step_kernel");
        check_cuda(cudaDeviceSynchronize(), "step_kernel");
        times[GpuStep] += seconds_since(step_kernel_begin);
        std::swap(grid[0], grid[1]);
        std::swap(grid[1], grid[2]);
    }

    double max_error(double time) {
        double time_factor = std::cos(frequency * time);
        const auto error_kernel_begin = Clock::now();
        error_kernel<<<error_blocks, THREADS>>>(grid[1], size, sine.data, time_factor, device_errors.data);
        check_cuda(cudaGetLastError(), "error_kernel");
        check_cuda(cudaDeviceSynchronize(), "error_kernel");
        times[GpuError] += seconds_since(error_kernel_begin);
        copy(host_errors.data(), device_errors.data, error_blocks * THREADS, cudaMemcpyDeviceToHost);

        const auto reduce_begin = Clock::now();
        double error = *std::max_element(host_errors.begin(), host_errors.end());
        times[HostReduce] += seconds_since(reduce_begin);
        return error;
    }

    void run(Clock::time_point program_begin) {
        init();
        times[InitTime] = seconds_since(program_begin);
        double error = max_error(0), max_all = error;
        MPI_Barrier(cart);
        for (int s = 0; s < n_steps; ++s) {
            double begin = MPI_Wtime();
            step(s == 0);
            times[StepTime] += MPI_Wtime() - begin;
            error = max_error((s + 1) * tau);
            max_all = std::max(max_all, error);
        }
        times[FinalError] = error;
        times[MaximumError] = max_all;
    }
};

int main(int argc, char** argv) {
    const auto program_begin = Clock::now();
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS)
        return 1;
    double global[MetricCount] = {};
    double reduction = 0;
    Clock::time_point finish_begin;
    int rank = -1;
    try {
        int grid_size = 0, n_steps = -1;
        int dims[3] = {0, 0, 0};
        double size_x = 0, size_y = 0, size_z = 0, tau = 0;
        for (int i = 1; i < argc; i += 2) {
            std::string key = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + key);
            const char* value = argv[i + 1];
            if (key == "--grid-size") grid_size = std::stoi(value);
            else if (key == "--n-steps") n_steps = std::stoi(value);
            else if (key == "--size-x") size_x = std::stod(value);
            else if (key == "--size-y") size_y = std::stod(value);
            else if (key == "--size-z") size_z = std::stod(value);
            else if (key == "--tau") tau = std::stod(value);
            else if (key == "--d-x") dims[0] = std::stoi(value);
            else if (key == "--d-y") dims[1] = std::stoi(value);
            else if (key == "--d-z") dims[2] = std::stoi(value);
            else throw std::invalid_argument("Unknown option: " + key);
        }
        int periodic[3] = {1, 0, 1};
        MPI_Comm cart;
        MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periodic, 0, &cart);
        select_gpu(cart);
        {
            SolveSystem solve_system(grid_size, n_steps, size_x, size_y, size_z, tau, cart, dims);
            rank = solve_system.rank;
            solve_system.run(program_begin);
            finish_begin = Clock::now();
            // Для каждого этапа берём максимум накопленного времени по процессам.
            MPI_Reduce(solve_system.times, global, MetricCount, MPI_DOUBLE, MPI_MAX, 0, cart);
            reduction = seconds_since(finish_begin);
        }
        MPI_Comm_free(&cart);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    if (rank == 0) {
        const auto end = Clock::now();
        const double total = std::chrono::duration<double>(end - program_begin).count();
        const double completion = std::chrono::duration<double>(end - finish_begin).count();
        std::cout << std::setprecision(17)
                  << "Execution time: " << global[StepTime] << " s\n"
                  << "Final error: " << global[FinalError] << "\n"
                  << "Maximum error: " << global[MaximumError] << "\n"
                  << "Total time: " << total << " s\n"
                  << "Initialization time: " << global[InitTime] << " s\n"
                  << "Completion time: " << completion << " s\n"
                  << "MPI exchange time: " << global[ExchangeTime] << " s\n"
                  << "MPI final reduction time: " << reduction << " s\n"
                  << "GPU initialization kernel: " << global[GpuInit] << " s\n"
                  << "GPU pack time: " << global[GpuPack] << " s\n"
                  << "GPU unpack time: " << global[GpuUnpack] << " s\n"
                  << "GPU step time: " << global[GpuStep] << " s\n"
                  << "GPU error time: " << global[GpuError] << " s\n"
                  << "CPU error reduction time: " << global[HostReduce] << " s\n"
                  << "CPU to GPU time: " << global[HostToDevice] << " s\n"
                  << "GPU to CPU time: " << global[DeviceToHost] << " s\n";
    }
    return 0;
}
