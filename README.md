# MonteCarlo-Katz

## Overview
MC-Katz and MC-KatzP are GPU-accelerated algorithms for approximating Katz centrality using Monte Carlo estimations based random walks. MC-Katz approximates the truncated form of Katz centrality, while MC-KatzP approximates the original form using probablistic walk lengths.

## Publication
Garrett W. Cornett, Minh Phu Vuong, and Chul-Ho Lee. 2026. Efficient Monte Carlo Algorithms for Approximating Katz Centrality on Large Graphs. In *Proceedings of the 19th ACM International Conference on Web Search and Data Mining (WSDM ’26)*.

## Compilation
To compile MC-Katz, use the following command:
```
nvcc -arch=sm_60 -rdc=true MC-Katz.cu CSR.cpp Xoshiro.cu -o MC-Katz
```

To compile MC-KatzP, use the following command:
```
nvcc -arch=sm_60 -rdc=true MC-KatzP.cu CSR.cpp Xoshiro.cu -o MC-KatzP
```

## Usage
After compiling, run the programs using the following commands:

#### MC-Katz
```
./MC-Katz <Input File> <Walks/Node> <Walk Length>
```
##### Arguments:
- Input File: path to edge list file (e.g. `./Dataset/web-Google-SCC.txt`)
- Walks/Node: number of random walks per node used in Monte Carlo estimation (e.g. `1000`)
- Walk Length: length of truncated walks for Katz centrality approximation (e.g. `6`)

#### MC-KatzP
```
./MC-KatzP <Input File> <Walks/Node> 
```
##### Arguments:
- Input File: path to edge list file (e.g. `./Dataset/web-Google-SCC.txt`)
- Walks/Node: number of random walks per node used in Monte Carlo estimation (e.g. `1000`)

## Dependencies
- NVIDIA GPU with CUDA support
- CUDA Toolkit (nvcc compiler)

## Note
Input file must be preprocessed in the following ways:
- Input graph is transposed
- Largest strongly connected component is extracted
- Vertex IDs are contiguous in range $[0, |V|-1]$


