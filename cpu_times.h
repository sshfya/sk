#ifndef CPU_TIMES_H
#define CPU_TIMES_H

#include <chrono>
#include <iomanip>
#include <iostream>

using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

enum Metric {
    InitTime, InitLoopTime, StepTime, BoundaryTime, UpdateTime, ErrorTime,
    ExchangeTime, FinalError, MaximumError, MetricCount
};

inline void print_times(const double times[], double total, double completion, double reduction) {
    std::cout << std::setprecision(17)
              << "Execution time: " << times[StepTime] << " s\n"
              << "Final error: " << times[FinalError] << '\n'
              << "Maximum error: " << times[MaximumError] << '\n'
              << "Total time: " << total << " s\n"
              << "Initialization time: " << times[InitTime] << " s\n"
              << "Completion time: " << completion << " s\n"
              << "Grid initialization loop: " << times[InitLoopTime] << " s\n"
              << "Boundary time: " << times[BoundaryTime] << " s\n"
              << "Step loop time: " << times[UpdateTime] << " s\n"
              << "CPU error time: " << times[ErrorTime] << " s\n"
              << "MPI exchange time: " << times[ExchangeTime] << " s\n"
              << "MPI final reduction time: " << reduction << " s\n";
}

#endif
