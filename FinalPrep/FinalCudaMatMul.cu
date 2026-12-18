// matrix multiply in cuda

#include <cstdint>
#include <cuda_runtime.h>
#include <iostream>
using namespace std;

__host__ void printMatrix(const float* M, uint64_t N) {
    for (uint64_t i = 0; i < N; i++) {
        for (uint64_t j = 0; j < N; j++) {
            cout << M[i*N + j] << "\t";
        }
        cout << endl;
    }
}

// kernel
__global__ void matMul(const float *A, const float *B, const uint64_t N, float *C) {
    uint64_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < N && y < N) {
        float sum = 0;
        for (uint64_t i = 0; i < N; i++) {
            sum += A[y*N + i]*B[i*N + x];
        }
        C[y*N + x] = sum;
    }
}

int main() {
    uint64_t N = 50;
    dim3 threads(16, 16);
    dim3 blocks((N + 15)/16, (N + 15)/16);
    uint64_t size = sizeof(float) * N * N;
    float *A = new float[N*N];
    float *B = new float[N*N];
    float *C = new float[N*N];

    // initialize arrays:
    for (uint64_t i = 0; i < N*N; i++) {
        A[i] = i;
        B[i] = i+1;
    }

    // allocate mem on GPU
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

    // execute kernel
    matMul<<<blocks, threads>>>(d_A, d_B, N, d_C);

    // copy to CPU
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);

    // free GPU memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    printMatrix(C, N);

    delete[] A;
    delete[] B;
    delete[] C;
}