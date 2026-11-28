# CLAUDE.md

Trabalho final de APCP (UFMG): IP lookup IPv4 (longest prefix match) com 3D Bloom Filter em CUDA, numa GTX 1050 Ti.
Especificação completa, restrições e metodologia: @docs/PROPOSTA.md

## Comandos

- `make` → compila `bin/ip_lookup` (release, `-O3 -lineinfo`)
- `make check` → teste do ambiente (GPU, CC 6.1, banda)
- `make debug` / `make memcheck ARGS="<prefixes> <queries>"` → build com `-G` e `compute-sanitizer`
- `./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin`
- Dados: `scripts/download_routeviews.sh`, `scripts/extract_prefixes.sh`, `python scripts/pcap_to_queries.py` (ativar antes com `source .venv/bin/activate`)

## Regras do ambiente (não negociáveis)

- GPU Pascal, **sm_61**: todo código compila com `-gencode arch=compute_61,code=sm_61`. Não usar recursos de CC ≥ 7.0 (tensor cores, `__reduce_*_sync`, cp.async etc.).
- **CUDA 12.9 apenas.** Nunca instalar CUDA 13, os pacotes `cuda`/`cuda-toolkit` sem versão nem drivers NVIDIA dentro do WSL.
- Compilador host: `g++-14` (o Makefile detecta). Não usar `-allow-unsupported-compiler`.
- Profiling: **Nsight Compute e nvprof não funcionam aqui** (Pascal + WSL). Medir com `GpuTimer` (cudaEvent), conforme a seção 5 da proposta.
- VRAM de 4 GiB e RAM do WSL de cerca de 5 GB: dimensionar lotes e estruturas de acordo.

## Convenções

- Código em C++17/CUDA. Comentários e mensagens em português.
- Toda nova versão de kernel precisa ser validada contra a referência em CPU (100% dos resultados iguais) antes de ser medida.
- Resultados de experimentos vão em `results/*.csv` (uma linha por execução). Gráficos são gerados por script a partir dos CSVs.
- Headers compartilhados em `src/*.cuh`. Ferramentas de dados em `scripts/`.

## Arquivos que não devem ser lidos inteiros

`data/` contém arquivos grandes (RIB de cerca de 100 MB, cerca de 1 milhão de prefixos, consultas binárias). Inspecionar só com `head`, `wc -l` ou `ls -lh`. `.venv/` e `bin/` são gerados.
