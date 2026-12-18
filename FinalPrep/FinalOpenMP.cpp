// OpenMP Practice for Final

#include <omp.h>
#include <cstdint>
#include <iostream>
using namespace std;

void printMatrix(const uint64_t* M, uint64_t N) {
    for (uint64_t i = 0; i < N; i++) {
        for (uint64_t j = 0; j < N; j++) {
            cout << M[i*N + j] << "\t";
        }
        cout << endl;
    }
}

int main() {
    // matrix multiply
    uint64_t N = 100;
    uint64_t  *A = new uint64_t[N*N];
    uint64_t  *B = new uint64_t[N*N];
    uint64_t  *C = new uint64_t[N*N];

    // initialize:
    for (uint64_t i = 0; i < N*N; i++) {
        A[i] = i;
        B[i] = 2*i;
    }

    // multiply:
    #pragma omp parallel for num_threads(4)
    for (uint64_t i = 0; i < N; i++) {
        for (uint64_t j = 0; j < N; j++) {
            uint64_t sum = 0;
            for (uint64_t k = 0; k < N; k++) {
                sum += A[i*N + k] * B[k * N + j];
            }
            C[i*N + j] = sum;
        }
    }

    printMatrix(C, N);
}