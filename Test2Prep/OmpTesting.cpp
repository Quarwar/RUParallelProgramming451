#include <cstdint>
#include <iostream>
#include <omp.h>
#include <cmath>
using namespace std;

/*  OMP Testing
    Compile: g++ -O2 -mavx2 -fopenmp OmpTesting.cpp -o OmpTesting
*/

uint64_t dotProduct(const uint32_t N, const uint32_t *A, uint32_t *B) {
    uint64_t sum = 0;
    // static scheduling assigns 2 indices per thread in a fixed order:
    // T0: 0-1, T1: 2-3: T2: 4-5: T3: 6-7 T0: 8-9 ...
    // Each cache line is 64 bytes - 16 32-bit integers; we schedule by 16 to avoid
    // false-sharing (cache-coherence delays due to cache invalidation)
    #pragma omp parallel for num_threads(4) schedule(static, 16) reduction(+:sum)
    for (uint32_t i = 0; i < N; i++) {
        sum += A[i] * B[i];
        B[i] = 0; // modifying B (if not writing, no need for false-sharing safeguard)
        #pragma omp critical 
        {
            cout << "Thread number #" << omp_get_thread_num() << " executed index " << i << "\n";
        }
    }

    return sum;
}

uint64_t primeCounter(const uint64_t N) {
    uint64_t count = 0;
    // schedule(static, 1) - has a lot of scheduling overhead in comparison to workload
    // schedule(static, 100) - less scheduling overhead; also resolves workload issues with
    // bigger numbers having more to do
    #pragma omp parallel for schedule(static, 100) reduction(+:count)
    for (uint64_t i = 2; i <= N; i++) {
        for (uint64_t j = 2; j <= static_cast<uint64_t>(sqrt(i)); j++) {
            if (i % j == 0) {goto NOT_PRIME;}
        }
        count++;
        NOT_PRIME:
    }

    return count;
}

int main() {
    // #pragma omp parallel - creates a team of threads
    // #pragma omp parallel for - distributes a a team of threads across different loop indices
    // #pragma omp parallel for schedule(static, N) - distributes threads in even blocks of N 
    // #pragma omp parallel for schedule(dynamic, N) - distributes threads in blocks of N, first-come first-serve
    
    uint32_t N = 50;
    uint32_t *A = new uint32_t[N];
    uint32_t *B = new uint32_t[N];
    for (uint32_t i = 0; i < N; i++) {
        A[i] = i;
        B[i] = 2*i;
    }

    uint64_t dotProd = dotProduct(N, A, B);
    printf("Final dot product value: %li\n", dotProd);
    delete[] A;
    delete[] B;

    N = 1'000'000;
    uint64_t count = primeCounter(N);
    cout << "Number of primes up to a Million: " << count << "\n";


    // Testing:
    // #pragma omp parallel 
    // {
    //     #pragma omp single 
    //     cout << "Total Threads: " << omp_get_max_threads() << "\n";
    //     #pragma omp critical 
    //     cout << "Hello from thread # " << omp_get_thread_num() << "\n";

    //     #pragma omp barrier
    //     #pragma omp critical
    //     cout << "Hello again from thread # " << omp_get_thread_num() << "\n";
    // }
    return 0;
}