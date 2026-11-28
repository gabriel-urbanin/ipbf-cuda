# TP APCP — IP Lookup via 3D Bloom Filter (CUDA)

Ambiente: i7-8750H · 8 GB RAM · **GTX 1050 Ti (Pascal, CC 6.1)** · Windows + WSL2.

Este README cobre **instalação e uso**. A especificação do trabalho e a metodologia de medição estão em [`docs/PROPOSTA.md`](docs/PROPOSTA.md).

> ⚠️ **Três restrições da GTX 1050 Ti que definem todo o setup**
> 1. **Driver Windows: use a série R580 (581.xx).** A partir da série 590 a NVIDIA retirou o suporte às GTX 10. Não atualize para 590+.
> 2. **CUDA Toolkit: use 12.9.** O CUDA 13.0 removeu a compilação para Maxwell/Pascal/Volta.
> 3. **O Nsight Compute não roda na 1050 Ti.** O suporte a Pascal saiu na versão 2020.1, e no WSL os profilers só funcionam de Volta em diante. Veja a seção *Profiling* abaixo.

---

## 1. No Windows (uma vez)

1. **Driver NVIDIA da série R580.** Em <https://www.nvidia.com/Download/index.aspx> escolha *GeForce GTX 1050 Ti (Notebooks)*, tipo Game Ready ou Studio, e pegue a versão **581.xx** mais recente. Instale com *Instalação personalizada → Instalação limpa*.
   - **Não** instale nenhum driver NVIDIA dentro do WSL. O driver do Windows já é exposto ao Linux.
   - Para o Windows Update não trocar o driver, desative a atualização automática de drivers.
2. **Notebook com Optimus (Intel + NVIDIA):** no Painel de Controle NVIDIA → *Gerenciar configurações 3D*, deixe o *processador gráfico preferencial* em "Processador NVIDIA de alto desempenho" e ligue o carregador na tomada durante os benchmarks.
3. **Memória do WSL (recomendado com 8 GB de RAM).** Crie `C:\Users\<você>\.wslconfig`:
   ```ini
   [wsl2]
   memory=5GB
   swap=4GB
   processors=12
   ```
   Depois rode `wsl --shutdown` no PowerShell e abra o WSL de novo.
4. Atualize o kernel do WSL: `wsl --update` no PowerShell.

## 2. No WSL

Copie esta pasta para o **sistema de arquivos do Linux** (ex.: `~/apcp-bloom`). Compilar em `/mnt/c/...` é bem mais lento.

```bash
cd ~/apcp-bloom
chmod +x setup_wsl_cuda.sh scripts/*.sh
./setup_wsl_cuda.sh
source ~/.bashrc
```

O script:
- confere se a GPU aparece no WSL (`nvidia-smi`) e se o driver está na faixa certa (576–589, ou seja, série R580);
- instala compiladores (incluindo o GCC 14, exigido pelo CUDA 12.9), CMake, gdb, `bgpdump` (lê os RIBs do RouteViews) e `libpcap` (lê traces);
- instala o **`cuda-toolkit-12-9`** pelo repositório da NVIDIA para WSL e trava a versão com `apt-mark hold`;
- configura `PATH` e `LD_LIBRARY_PATH`;
- cria um venv Python (`numpy`, `pandas`, `matplotlib`, `dpkt`, `mmh3`);
- compila e roda `src/check_gpu.cu`. A saída deve mostrar `Compute capability : 6.1` e `Ambiente CUDA OK.`

## 3. Dados

### RouteViews (carga do filtro)
```bash
scripts/download_routeviews.sh 2026.11 20261101 0000     # ~100 MB .bz2
scripts/extract_prefixes.sh data/routeviews/rib.20261101.0000.bz2
# -> data/processed/prefixes.txt  ("a.b.c.d/len ASN"), ~1 milhão de prefixos IPv4
```
O script também mostra a distribuição por comprimento de prefixo, útil para dimensionar as camadas do filtro.

### CAIDA (tráfego de busca)
Os traces anonimizados exigem **cadastro e aceite da política de uso** em <https://www.caida.org/catalog/datasets/request_user_info_forms/passive_dataset_request/>. A aprovação pode levar alguns dias, então **peça já**.
Com acesso liberado, baixe os `.pcap.gz` para `data/caida/` e rode:
```bash
source .venv/bin/activate
python scripts/pcap_to_queries.py data/caida/*.pcap.gz -o data/processed/queries.bin
```
Enquanto o acesso não sai, gere carga sintética com base nos próprios prefixos:
```bash
python scripts/pcap_to_queries.py --synthetic 10000000 --prefixes data/processed/prefixes.txt -o data/processed/queries.bin
```

## 4. Compilar e rodar

```bash
make            # bin/ip_lookup  (-arch sm_61, -O3, -lineinfo)
./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin
make memcheck ARGS="data/processed/prefixes.txt data/processed/queries.bin"   # compute-sanitizer
make check      # reexecuta o teste do ambiente
```

O esqueleto em `src/main.cu` já carrega os dados, aloca memória na GPU e mede o kernel com `cudaEvent` (Mlookups/s). Falta implementar o filtro e o kernel.

## 5. Profiling

A proposta cita o Nsight Compute, que **não suporta a GTX 1050 Ti** em nenhuma versão atual. Opções, da mais simples para a mais completa:

| Opção | Onde roda | O que entrega |
|---|---|---|
| **A. Instrumentação própria** | WSL | Tempo de kernel (`cudaEvent`), throughput (Mlookups/s), banda efetiva (GB/s) comparada ao pico de 112 GB/s, ocupação teórica via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. Já funciona com este setup. |
| **B. `nvprof` no Windows nativo** | Windows | Métricas de hardware (`achieved_occupancy`, `gld_efficiency`, `dram_read_throughput`, `l2_tex_hit_rate`, `branch_efficiency`...). Exige CUDA 12.9 para Windows e Visual Studio 2022 Build Tools (C++). No Painel de Controle NVIDIA → *Desktop → Ativar configurações do desenvolvedor* → *Gerenciar contadores de desempenho da GPU* → "Permitir acesso a todos os usuários". O mesmo `.cu` compila no Windows com `nvcc -arch=sm_61`. |
| **C. Outra GPU (Volta ou mais nova)** | Cluster do DCC, Colab etc. | Nsight Compute completo, como está na proposta. |

Sugestão: desenvolver e medir throughput no WSL (A) e coletar as métricas de baixo nível com `nvprof` no Windows (B). Vale **avisar o professor e ajustar a seção 2 da proposta**, trocando "Nsight Compute" por "nvprof (métricas de hardware) + instrumentação com CUDA events".

## Estrutura

```
CLAUDE.md                instruções para o Claude Code (importa docs/PROPOSTA.md)
docs/PROPOSTA.md         especificação do trabalho e metodologia de profiling
setup_wsl_cuda.sh        instalação completa no WSL
Makefile                 build para sm_61 (release, debug, memcheck)
src/check_gpu.cu         teste do ambiente (propriedades + banda)
src/main.cu              esqueleto do IP lookup
src/io.cuh               leitura de prefixos e consultas
src/cuda_utils.cuh       CUDA_CHECK e GpuTimer
scripts/                 RouteViews -> prefixos; pcap CAIDA -> consultas;
                         patch_cuda_glibc.sh (corrige headers do CUDA p/ glibc 2.41+)
data/  results/          dados brutos/processados e resultados
```
