#include "cpu_times.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>

const double PI = 3.14159265358979323846;

struct Grid3D {
    int ny = 0, nz = 0;
    std::vector<double> data;
    Grid3D() {}
    Grid3D(const int n[3]) : ny(n[1] + 2), nz(n[2] + 2) {
        int count = 1;
        for (int d = 0; d < 3; ++d) {
            count *= n[d] + 2;
        }
        data.resize(count, 0);
    }
    double& operator()(int i, int j, int k) {
        return data[(i * ny + j) * nz + k];
    }
    double operator()(int i, int j, int k) const {
        return data[(i * ny + j) * nz + k];
    }
};

struct SolveSystem {
    double times[MetricCount] = {};
    int n_steps;
    double tau;
    int n[3];
    double size_x, size_y, size_z;
    double h[3], h2[3], frequency;
    Grid3D grid[3];
    MPI_Comm cart;
    int start[3];
    int rank, left[3], right[3];
    std::vector<double> send_left, send_right, recv_left, recv_right;

    SolveSystem(int grid_size, int steps, double length_x, double length_y,
                double length_z, double time_step, MPI_Comm process_grid, const int dims[3])
        : n_steps(steps), tau(time_step), size_x(length_x), size_y(length_y), size_z(length_z), cart(process_grid) {
        int global[3] = {grid_size, grid_size - 1, grid_size};
        int coords[3];
        MPI_Comm_rank(cart, &rank);
        MPI_Cart_coords(cart, rank, 3, coords);

        for (int d = 0; d < 3; ++d) {
            int base = global[d] / dims[d], rest = global[d] % dims[d];
            n[d] = base + (coords[d] < rest);
            start[d] = coords[d] * base + std::min(coords[d], rest);
            MPI_Cart_shift(cart, d, 1, &left[d], &right[d]);
        }

        h[0] = size_x / grid_size;
        h[1] = size_y / grid_size;
        h[2] = size_z / grid_size;
        for (int d = 0; d < 3; ++d)
            h2[d] = h[d] * h[d];

        frequency = PI * std::hypot(std::hypot(2 / size_x, 1 / size_y), 2 / size_z);

        for (int layer = 0; layer < 3; ++layer)
            grid[layer] = Grid3D(n);

        int max_size = std::max(n[0] * n[1], std::max(n[0] * n[2], n[1] * n[2]));
        send_left.resize(max_size);
        send_right.resize(max_size);
        recv_left.resize(max_size);
        recv_right.resize(max_size);
    }
    double exact_solution(int i, int j, int k, double time_factor) const {
        double x = (start[0] + i - 1) * h[0];
        double y = (start[1] + j) * h[1];
        double z = (start[2] + k - 1) * h[2];
        return std::sin(2 * PI * x / size_x)
             * std::sin(PI * y / size_y)
             * std::sin(2 * PI * z / size_z) * time_factor;
    }

    void init() {
        for (int i = 1; i <= n[0]; ++i)
            for (int j = 1; j <= n[1]; ++j)
                for (int k = 1; k <= n[2]; ++k)
                    grid[1](i,j,k) = exact_solution(i,j,k,1.0);
    }

    void exchange_faces(int axis, int count) {
        if (left[axis] == rank && right[axis] == rank) {
            recv_left.swap(send_right);
            recv_right.swap(send_left);
            return;
        }

        const auto exchange_begin = Clock::now();
        MPI_Sendrecv(&send_left[0], count, MPI_DOUBLE, left[axis], 2*axis,
                     &recv_right[0], count, MPI_DOUBLE, right[axis], 2*axis,
                     cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&send_right[0], count, MPI_DOUBLE, right[axis], 2*axis+1,
                     &recv_left[0], count, MPI_DOUBLE, left[axis], 2*axis+1,
                     cart, MPI_STATUS_IGNORE);
        times[ExchangeTime] += seconds_since(exchange_begin);
    }

    void apply_boundaries() {
        for (int j = 1, index = 0; j <= n[1]; ++j)
            for (int k = 1; k <= n[2]; ++k, ++index) {
                send_left[index] = grid[1](1,j,k);
                send_right[index] = grid[1](n[0],j,k);
            }
        exchange_faces(0, n[1] * n[2]);
        for (int j = 1, index = 0; j <= n[1]; ++j)
            for (int k = 1; k <= n[2]; ++k, ++index) {
                grid[1](0,j,k) = recv_left[index];
                grid[1](n[0]+1,j,k) = recv_right[index];
            }

        if (left[1] != MPI_PROC_NULL || right[1] != MPI_PROC_NULL) {
            for (int i = 1, index = 0; i <= n[0]; ++i)
                for (int k = 1; k <= n[2]; ++k, ++index) {
                    send_left[index] = grid[1](i,1,k);
                    send_right[index] = grid[1](i,n[1],k);
                }
            exchange_faces(1, n[0] * n[2]);
            for (int i = 1, index = 0; i <= n[0]; ++i)
                for (int k = 1; k <= n[2]; ++k, ++index) {
                    if (left[1] != MPI_PROC_NULL)
                        grid[1](i,0,k) = recv_left[index];
                    if (right[1] != MPI_PROC_NULL)
                        grid[1](i,n[1]+1,k) = recv_right[index];
                }
        }

        for (int i = 1, index = 0; i <= n[0]; ++i)
            for (int j = 1; j <= n[1]; ++j, ++index) {
                send_left[index] = grid[1](i,j,1);
                send_right[index] = grid[1](i,j,n[2]);
            }
        exchange_faces(2, n[0] * n[1]);
        for (int i = 1, index = 0; i <= n[0]; ++i)
            for (int j = 1; j <= n[1]; ++j, ++index) {
                grid[1](i,j,0) = recv_left[index];
                grid[1](i,j,n[2]+1) = recv_right[index];
            }
    }
    double laplacian(int i, int j, int k) const {
        double u = grid[1](i,j,k);
        return (grid[1](i-1,j,k) - 2*u + grid[1](i+1,j,k)) / h2[0]
             + (grid[1](i,j-1,k) - 2*u + grid[1](i,j+1,k)) / h2[1]
             + (grid[1](i,j,k-1) - 2*u + grid[1](i,j,k+1)) / h2[2];
    }
    void step(bool first) {
        auto begin = Clock::now();
        apply_boundaries();
        times[BoundaryTime] += seconds_since(begin);
        begin = Clock::now();
        double factor = (first ? 0.5 : 1) * tau * tau;
#pragma omp parallel for schedule(static)
        for (int i = 1; i <= n[0]; ++i)
            for (int j = 1; j <= n[1]; ++j)
                for (int k = 1; k <= n[2]; ++k)
                    grid[2](i,j,k) = (first ? grid[1](i,j,k)
                        : 2*grid[1](i,j,k) - grid[0](i,j,k)) + factor * laplacian(i,j,k);
        times[UpdateTime] += seconds_since(begin);
        grid[0].data.swap(grid[1].data);
        grid[1].data.swap(grid[2].data);
    }
    double max_error(double time) const {
        double error = 0, time_factor = std::cos(frequency * time);
        for (int i = 1; i <= n[0]; ++i)
            for (int j = 1; j <= n[1]; ++j)
                for (int k = 1; k <= n[2]; ++k) {
                    double exact = exact_solution(i,j,k,time_factor);
                    error = std::max(error, std::fabs(grid[1](i,j,k) - exact));
                }
        return error;
    }

    void run(Clock::time_point program_begin) {
        const auto init_begin = Clock::now();
        init();
        times[InitLoopTime] = seconds_since(init_begin);
        times[InitTime] = seconds_since(program_begin);
        auto error_begin = Clock::now();
        double error = max_error(0), max_all = error;
        times[ErrorTime] = seconds_since(error_begin);
        MPI_Barrier(cart);
        for (int s = 1; s <= n_steps; ++s) {
            double begin = MPI_Wtime();
            step(s == 1);
            times[StepTime] += MPI_Wtime() - begin;
            error_begin = Clock::now();
            error = max_error(s * tau);
            times[ErrorTime] += seconds_since(error_begin);
            max_all = std::max(max_all, error);
        }
        times[FinalError] = error;
        times[MaximumError] = max_all;
    }
};

int main(int argc, char** argv) {
    const auto program_begin = Clock::now();
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
        return 1;
    double global[MetricCount] = {};
    double reduction = 0;
    Clock::time_point finish_begin;
    int rank = -1;
    try {
        int grid_size = 0, n_steps = -1;
        int d_x = 0, d_y = 0, d_z = 0;
        double size_x = 0, size_y = 0, size_z = 0, tau = 0;
        for (int i = 1; i < argc; i += 2) {
            std::string key = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + key);

            const char* value = argv[i + 1];
            if (key == "--grid-size") grid_size = std::stoi(value);
            else if (key == "--n-steps") n_steps = std::stoi(value);
            else if (key == "--tau") tau = std::stod(value);
            else if (key == "--size-x") size_x = std::stod(value);
            else if (key == "--size-y") size_y = std::stod(value);
            else if (key == "--size-z") size_z = std::stod(value);
            else if (key == "--d-x") d_x = std::stoi(value);
            else if (key == "--d-y") d_y = std::stoi(value);
            else if (key == "--d-z") d_z = std::stoi(value);
            else throw std::invalid_argument("Unknown option: " + key);
        }
        int dims[3] = {d_x, d_y, d_z};

        int periodic[3] = {1, 0, 1};
        MPI_Comm cart;
        MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periodic, 0, &cart);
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
        print_times(global, total, completion, reduction);
    }
    return 0;
}
