// CUDA Practice for the Final

#include <cstdint>
#include <iostream>
#include <cuda_runtime.h>
using namespace std;

// __global__ (kernel—called on CPU, executed on GPU) // must have return type void
// __device__ (called on GPU, executed on GPU)
// __host__ (called on CPU, executed on CPU)]

// Sample Dot Product Calculator
__global__ void dotProduct(const float a[], const float b[], const uint64_t N, float c[]) {
    uint64_t index = blockIdx.x * blockDim.x + threadIdx.x;
    // __shared__ float data[blockDim.x]; // incorrect; cannot use blockDim.x for declaring array memory
    extern __shared__ float data[];

    // make sure this thread is active
    if (index < N) {
        data[threadIdx.x] = a[index] * b[index];
    } else {
        data[threadIdx.x] = 0; // else statement with zero values is important; all threads, even the inactive ones,
        // must eventually hit the __syncthreads() barrier below
    }

    uint64_t thread = threadIdx.x;
    for (uint64_t i = 1; i < blockDim.x; i*=2) {
        if (thread % (2*i) == 0 && thread + i < blockDim.x) {
            data[thread] = data[thread] + data[thread + i];
        }
        __syncthreads(); // Similar to #pragma omp barrier - applies to all threads in a block
            // All threads must reach the barrier before the program continues
    }

    // store data to c[], finish computation on the CPU
    if (thread == 0) {
        c[blockIdx.x] = data[0];
    }
}

int main() {
    uint64_t N = 1000;
    uint64_t threads = 256;
    uint64_t blocks = (N + threads - 1)/threads;
    float *A = new float[N];
    float *B = new float[N];
    float *C = new float[blocks];

    // initialize arrays:
    for (uint64_t i = 0; i < N; i++) {
        A[i] = i;
        B[i] = 2*i;
    }

    // allocate memory on GPU
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, blocks*sizeof(float));

    // copy memory to GPU
    cudaMemcpy(d_A, A, N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N*sizeof(float), cudaMemcpyHostToDevice);

    // execute kernel:
    // threads * sizeof(float) is the number of bytes allocated for the extern __shared__ data[]
    dotProduct<<<blocks, threads, threads * sizeof(float)>>>(d_A, d_B, N, d_C); // not synchronized; CPU program keeps executing

    // copy back to CPU
    // cudaDeviceSynchronize(); // blocks CPU until GPU finishes
    cudaMemcpy(C, d_C, blocks*sizeof(float), cudaMemcpyDeviceToHost); // synchronized; waits for kernel to finish

    // free allocated GPU memory:
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    // finish loop:
    double dot = 0;
    for (uint64_t i = 0; i < blocks; i++) {
        dot += C[i];
    }

    cout << "Final dot product: " << dot << "\n";

    delete[] A;
    delete[] B;
    delete[] C;
}

