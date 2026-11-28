// Ponto de entrada do TP: IP Lookup via 3D Bloom Filter em CUDA.
// Esqueleto: carrega prefixos e IPs de busca, reserva memória na GPU e
// mede o tempo do kernel. A estrutura do filtro e o kernel são seus.
//
// Uso: ./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include "cuda_utils.cuh"
#include "io.cuh"

// TODO: definir layout do 3D Bloom Filter (dimensões, nº de hashes, bits)
// TODO: construir o filtro (CPU ou GPU) a partir dos prefixos

__global__ void lookup_kernel(const uint32_t* __restrict__ ips, int n,
                              int32_t* __restrict__ out /*, filtro... */) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // TODO: consultar o filtro para os comprimentos de prefixo e escrever o resultado
    out[i] = -1;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "uso: %s <prefixes.txt> <queries.bin>\n", argv[0]);
        return 1;
    }
    std::vector<Prefix> prefixes = load_prefixes(argv[1]);
    std::vector<uint32_t> queries = load_queries(argv[2]);
    printf("Prefixos: %zu | Consultas: %zu\n", prefixes.size(), queries.size());

    const int n = static_cast<int>(queries.size());
    uint32_t* d_ips;
    int32_t* d_out;
    CUDA_CHECK(cudaMalloc(&d_ips, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_ips, queries.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    const int threads = 256, blocks = (n + threads - 1) / threads;
    lookup_kernel<<<blocks, threads>>>(d_ips, n, d_out);  // aquecimento
    CUDA_CHECK(cudaGetLastError());

    GpuTimer t;
    t.start();
    lookup_kernel<<<blocks, threads>>>(d_ips, n, d_out);
    float ms = t.stop();
    CUDA_CHECK(cudaGetLastError());

    printf("Kernel: %.3f ms | Throughput: %.2f Mlookups/s\n", ms, n / (ms * 1e3));

    cudaFree(d_ips);
    cudaFree(d_out);
    return 0;
}
