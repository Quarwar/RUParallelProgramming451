#include <iostream>
#include <immintrin.h>
#include <cstdint>
#include <random>
using namespace std;

// AVX2 - YMM registers (each holds 256 bits, 32 bytes) // 16 registers
// AVX512 - ZMM registers (each holds 512 bits, lower half is YMM registers) // 32 registers
void vectorAdd(const float* A, const float*B, float*C) {
    __m256 va = _mm256_loadu_ps(A);
    __m256 vb = _mm256_loadu_ps(B);

    va = _mm256_add_ps(va, vb);
    _mm256_storeu_ps(C, va);
}

// assume N is a multiple of 8
double vectorDotProduct(const float*A, float*B, const uint64_t N) {
    for (uint64_t i = 0; i < N; i+=8) {
        __m256 va = _mm256_loadu_ps(&A[i]);
        __m256 vb = _mm256_loadu_ps(&B[i]);
        va = _mm256_mul_ps(va, vb);
        _mm256_storeu_ps(&B[i], va);
    }

    double sum = 0;
    for (uint64_t i = 0; i < N; i++) {
        sum += B[i];
    }
    return sum;
}

// better vector dot prod // assume N is a mult. of 8
double vectorDotProdImproved(const float*A, const float*B, const uint64_t N) {
    __m256 sum = _mm256_setzero_ps();
    for (uint64_t i = 0; i < N; i+=8) {
        __m256 va = _mm256_loadu_ps(&A[i]);
        __m256 vb = _mm256_loadu_ps(&B[i]);

        sum = _mm256_fmadd_ps(va, vb, sum);
    }
    float C[8];
    _mm256_storeu_ps(C, sum);

    double output = 0;
    for (int i = 0; i < 8; i++) {
        output += C[i];
    }
    return output;
}

int main() {
    const uint64_t N = 1024;

    float* A = new float[N];
    float* B = new float[N];

    // Initialize random floats between 0 and 10
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<float> dist(0.0f, 10.0f);

    for (uint64_t i = 0; i < N; i++) {
        A[i] = dist(gen);
        B[i] = dist(gen);
    }

    double result = vectorDotProdImproved(A, B, N);

    cout << "Dot product: " << result << endl;

    delete[] A;
    delete[] B;

    return 0;
}