# Proposta do trabalho: IP Lookup via 3D Bloom Filter em CUDA

Trabalho final de **Arquitetura e Programação de Computadores Paralelos (UFMG)**. Autor: Gabriel Urbanin Tavares.
Esta é a versão revisada da proposta original. A metodologia de profiling foi trocada porque o Nsight Compute não suporta a GPU disponível (ver seção 5).

## 1. Objetivo

Projetar, implementar e otimizar um mecanismo de **IP Lookup (Longest Prefix Match, LPM) para IPv4** com a estrutura probabilística **3D Bloom Filter**, em C/C++ com CUDA. O trabalho precisa:

- popular o filtro com uma tabela BGP real (RouteViews);
- processar em lote, na GPU, os IPs de destino de um tráfego real (CAIDA);
- validar a corretude contra uma implementação de referência em CPU;
- medir e explicar o desempenho de cada otimização.

## 2. Algoritmo

### 2.1 Base: LPM com Bloom filters

Este é o esquema clássico (Dharmapurikar et al., 2003):

1. Há um Bloom filter por comprimento de prefixo (/0 a /32), e cada um guarda os prefixos daquele comprimento.
2. Para um IP de destino, consultam-se todos os filtros com `ip & mask(L)`. O resultado é um *match vector*, com um bit por comprimento.
3. A tabela hash exata é sondada do maior comprimento marcado para o menor, até achar o prefixo de verdade. Falsos positivos do filtro custam apenas sondagens extras e nunca resultados errados.
4. O resultado é o *next hop* do prefixo mais longo encontrado, ou "sem rota".

### 2.2 3D Bloom Filter

<!-- PREENCHER: definição exata da estrutura usada no trabalho -->
> **[A definir pelo autor.]** Descrever aqui:
> - quais são as três dimensões da estrutura e como cada prefixo é mapeado nelas;
> - número de funções hash (k), funções usadas (ex.: MurmurHash3, multiplicativa) e tamanho em bits;
> - como os comprimentos de prefixo são agrupados (um filtro por comprimento, expansão de prefixos, etc.);
> - onde fica o next hop e como falsos positivos são resolvidos (tabela hash na GPU, por exemplo);
> - taxa de falso positivo alvo e orçamento de memória (cabe em 4 GiB de VRAM).

### 2.3 Paralelização na GPU (plano inicial)

- Uma thread por IP consultado, com lotes de milhões de consultas.
- O filtro e a tabela de resolução são construídos na CPU e copiados uma vez para a memória global. A construção na GPU é opcional.
- O kernel lê o filtro somente para leitura (`const __restrict__` e `__ldg`).

## 3. Ambiente (restrições fixas)

| Item | Valor | Observação |
|---|---|---|
| GPU | GTX 1050 Ti notebook, **Pascal, CC 6.1**, 6 SMs, 4 GiB, L2 1 MiB, 48 KiB de shared por bloco | compilar sempre com `-gencode arch=compute_61,code=sm_61` |
| CPU / RAM | i7-8750H (6C/12T), 8 GB (WSL limitado a cerca de 5 GB) | |
| SO | Windows + WSL2, Ubuntu 26.04 (glibc 2.43) | |
| Driver | **582.78** (série R580, a última com suporte a Pascal) | não instalar 590 ou mais recente |
| CUDA | **12.9** (`/usr/local/cuda-12.9`) | o CUDA 13 removeu Pascal, não atualizar |
| Compilador host | **g++-14** (`nvcc -ccbin g++-14`) | o CUDA 12.9 não aceita GCC 15 |
| Headers do CUDA | corrigidos para o glibc 2.41+ (`scripts/patch_cuda_glibc.sh`) | refazer se reinstalar o CUDA |

Medidas de referência (`make check`): banda teórica de **112 GB/s**. A banda efetiva medida com SAXPY foi de **92 GB/s** (82%) e é o teto prático de banda para os kernels.

## 4. Dados

- **Tabela de roteamento:** snapshot RIB do RouteViews (`route-views2`). O `scripts/extract_prefixes.sh` converte em `data/processed/prefixes.txt`, uma linha por prefixo IPv4 único no formato `a.b.c.d/len ASN_origem`. São cerca de 1 milhão de prefixos. O ASN de origem é usado como next hop sintético.
- **Consultas:** `data/processed/queries.bin`, uma sequência de `uint32` little-endian com os IPs de destino na ordem dos pacotes.
  - **Pendente:** o acesso aos traces CAIDA ainda não foi liberado. Por enquanto, as consultas são **sintéticas** (`pcap_to_queries.py --synthetic N`), com IPs sorteados dentro dos prefixos. Quando o CAIDA chegar, o mesmo script converte os `.pcap.gz`.
  - Os experimentos devem informar qual carga foi usada, porque a distribuição sintética é diferente do tráfego real.

## 5. Metodologia de desempenho (revisada: sem Nsight Compute)

### 5.1 Por que mudou

- O **Nsight Compute removeu o suporte a Pascal (SM 6.x) na versão 2020.1**. Nenhuma versão atual roda na GTX 1050 Ti.
- No **WSL2, os profilers da NVIDIA só suportam Volta ou mais recente**, e a coleta de eventos e métricas do `nvprof` não funciona no WSL.
- A ferramenta indicada pela NVIDIA para Pascal é o **`nvprof`**, que só coleta métricas de hardware fora do WSL.

### 5.2 Nível 1: instrumentação própria (WSL, em todo experimento)

- **Tempo:** `cudaEvent` (`GpuTimer` em `src/cuda_utils.cuh`), medindo separadamente H2D, kernel, D2H e o tempo de ponta a ponta.
- **Protocolo:** 1 a 3 execuções de aquecimento e depois **N = 30** repetições. Reportar a **mediana** e o intervalo interquartil.
- **Métricas derivadas:**
  - **throughput** em Mlookups/s (kernel e ponta a ponta);
  - **banda efetiva** em GB/s (bytes lidos e escritos estimados ÷ tempo do kernel), comparada a 92 GB/s (medido) e 112 GB/s (teórico);
  - **ocupação teórica** via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, mais registradores e shared por thread (`-Xptxas -v`);
  - **taxa de falso positivo** medida (consultas ao filtro que não se confirmam na resolução exata) e número médio de sondagens por lookup;
  - **speedup** em relação à referência em CPU, single-thread e, se houver, OpenMP com 12 threads.
- **Varreduras:** tamanho do lote (10^4 a 10^7), threads por bloco (64 a 1024), parâmetros do filtro (k, bits por elemento).

### 5.3 Nível 2: métricas de hardware com `nvprof` (Windows nativo)

Requer o CUDA 12.9 para Windows, o Visual Studio 2022 Build Tools (C++) e o acesso aos contadores liberado no Painel de Controle NVIDIA. O mesmo `.cu` compila com `nvcc -arch=sm_61`. Métricas planejadas:

`achieved_occupancy`, `sm_efficiency`, `warp_execution_efficiency`, `branch_efficiency`, `gld_efficiency`, `gld_transactions_per_request`, `dram_read_throughput`, `l2_tex_read_hit_rate`, `tex_cache_hit_rate`, `stall_memory_dependency`, `ipc`.

São usadas para explicar o efeito de cada otimização (coalescência, cache, divergência).

### 5.4 Corretude

- **Referência em CPU** (trie binária ou hash por comprimento): o resultado da GPU tem que ser **idêntico** para 100% das consultas.
- `make memcheck`: o `compute-sanitizer` funciona em Pascal no WSL.

## 6. Plano de otimizações (cada versão medida pelo protocolo da seção 5)

1. **v0:** referência em CPU.
2. **v1:** kernel ingênuo, com filtro e tabela em memória global.
3. **v2:** layout do filtro favorável a cache (bits do mesmo IP próximos, *blocked Bloom filter*), `__ldg`/`const __restrict__`.
4. **v3:** parâmetros pequenos em `__constant__` e redução de divergência entre comprimentos de prefixo.
5. **v4:** ajuste de bloco e ocupação.
6. **v5:** pipeline com streams sobrepondo H2D, kernel e D2H em lotes.

## 7. Saídas esperadas

- `results/*.csv`: uma linha por execução (versão, parâmetros, tamanho do lote, tempos, throughput, FP rate).
- Gráficos gerados por scripts Python a partir dos CSVs (`matplotlib`).
- Relatório final com a análise de cada otimização.

## 8. Pendências

- [ ] Definir a estrutura do 3D Bloom Filter (seção 2.2).
- [ ] Acesso aos traces CAIDA.
- [ ] Configurar o `nvprof` no Windows nativo (seção 5.3).
- [ ] Comunicar ao professor a troca do Nsight Compute.
