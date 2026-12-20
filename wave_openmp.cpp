#include "cpu_times.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <iomanip>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

const double PI = 3.14159265358979323846;

struct Grid3D {
    int ny = 0, nz = 0;
    std::vector<double> data;
    Grid3D() {}
    Grid3D(const int n[3]) : ny(n[1] + 2), nz(n[2] + 2) {
        std::size_t count = 1;
        for (int d = 0; d < 3; ++d) {
            count *= n[d] + 2;
        }
        data.resize(count, 0);
    }
    double& operator()(int i, int j, int k) {
        return data[(std::size_t(i) * ny + j) * nz + k];
    }
    double operator()(int i, int j, int k) const {
        return data[(std::size_t(i) * ny + j) * nz + k];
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

    SolveSystem(int grid_size, int steps, double length_x, double length_y,
                double length_z, double time_step)
        : n_steps(steps), tau(time_step),
          size_x(length_x), size_y(length_y), size_z(length_z) {
        n[0] = grid_size; n[1] = grid_size - 1; n[2] = grid_size;
        h[0] = size_x / grid_size;
        h[1] = size_y / grid_size;
        h[2] = size_z / grid_size;
        for (int d = 0; d < 3; ++d)
            h2[d] = h[d] * h[d];
        frequency = PI * std::hypot(std::hypot(2 / size_x, 1 / size_y), 2 / size_z);
        for (int layer = 0; layer < 3; ++layer)
            grid[layer] = Grid3D(n);
        omp_set_dynamic(0);
    }
    void init() {
        for (int i = 1; i <= n[0]; ++i)
            for (int j = 1; j <= n[1]; ++j)
                for (int k = 1; k <= n[2]; ++k) {
                    double x = (i - 1) * h[0], y = j * h[1], z = (k - 1) * h[2];
                    grid[1](i,j,k) = std::sin(2 * PI * x / size_x)
                                        * std::sin(PI * y / size_y)
                                        * std::sin(2 * PI * z / size_z);
                }
    }

    void apply_boundaries() {
        for (int j = 1; j <= n[1]; ++j)
            for (int k = 1; k <= n[2]; ++k) {
                grid[1](0,j,k) = grid[1](n[0],j,k);
                grid[1](n[0]+1,j,k) = grid[1](1,j,k);
            }
        for (int i = 1; i <= n[0]; ++i)
            for (int j = 1; j <= n[1]; ++j) {
                grid[1](i,j,0) = grid[1](i,j,n[2]);
                grid[1](i,j,n[2]+1) = grid[1](i,j,1);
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
    double sol(double x, double y, double z, double exact_time) const {
        return std::sin(2 * PI * x / size_x)
                        * std::sin(PI * y / size_y)
                        * std::sin(2 * PI * z / size_z) * exact_time;

    }
    double max_error(double time) const {
        double error = 0, exact_time = std::cos(frequency * time);
        for (int i = 1; i <= n[0]; ++i)
            for (int j = 1; j <= n[1]; ++j)
                for (int k = 1; k <= n[2]; ++k) {
                    double x = (i - 1) * h[0], y = j * h[1], z = (k - 1) * h[2];
                    error = std::max(error, std::fabs(grid[1](i,j,k) - sol(x, y, z, exact_time)));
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
        for (int s = 0; s <= n_steps; ++s) {
            if (s > 0) {
                const auto begin = Clock::now();
                step(s == 1);
                times[StepTime] += seconds_since(begin);
                error_begin = Clock::now();
                error = max_error(s * tau);
                times[ErrorTime] += seconds_since(error_begin);
                max_all = std::max(max_all, error);
            }
        }
        times[FinalError] = error;
        times[MaximumError] = max_all;
    }
};

int main(int argc, char** argv) {
    const auto program_begin = Clock::now();
    try {
        int grid_size = 0, n_steps = -1;
        double size_x = 0, size_y = 0, size_z = 0, tau = 0;
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + key);

            if (key == "--grid-size") grid_size = std::stoi(argv[++i]);
            else if (key == "--n-steps") n_steps = std::stoi(argv[++i]);
            else if (key == "--tau") tau = std::stod(argv[++i]);
            else if (key == "--size-x") size_x = std::stod(argv[++i]);
            else if (key == "--size-y") size_y = std::stod(argv[++i]);
            else if (key == "--size-z") size_z = std::stod(argv[++i]);
            else throw std::invalid_argument("Unknown option: " + key);
        }
        double times[MetricCount];
        Clock::time_point finish_begin;
        {
            SolveSystem solve_system(grid_size, n_steps, size_x, size_y, size_z, tau);
            solve_system.run(program_begin);
            std::copy_n(solve_system.times, MetricCount, times);
            finish_begin = Clock::now();
        }
        const auto end = Clock::now();
        print_times(times, std::chrono::duration<double>(end - program_begin).count(),
                    std::chrono::duration<double>(end - finish_begin).count(), 0.0);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
