#include <iostream>
#include <cmath>
#include <sys/time.h>
#include <fstream>
#include <iomanip>
#include <ctime>
#include <random>
#include <vector>
#include <algorithm>

#include "CSR.h"
#include "Xoshiro.h"

using namespace std;

 #define CUDA_CALL(x) do { if((x) != cudaSuccess) { \
    printf("Error at %s:%d\n",__FILE__,__LINE__); \
    return EXIT_FAILURE;}} while(0)


//-------------------------------------------------------------------------
//MonteCarloRandomWalk: function used to determine stopping point of each
//  random walk. Random walk length determined using geometric distribution
//  with success ratio alpha
//-------------------------------------------------------------------------
//Parameters:
//  rowIndex: array of integers corresponding to the number of non-zero
//            entries of each row with the recursive definition:
//              rowIndex[0] = 0
//              rowIndex[i + 1] = rowIndex[i] + NNZ entries of row i
//  colNNZ:   array of integers corresponding to the column index of every
//            row entry, in accordance with CSR format
//  katzScore:array of doubles, initialized to 0, used to accumulate Katz
//            scores
//  n:        number of nodes in graph
//  k:        number of walks performed starting at each node
//  seed:     seed for prng initialization
//-------------------------------------------------------------------------
//Return: no return value necessary, arrays passed by reference
//-------------------------------------------------------------------------
__global__
void KatzMonteCarloRandomWalk(int *rowIndex, int *colNNZ, double *katzScore, int n, unsigned long int k, unsigned long int seed){
    unsigned long long idx = threadIdx.x + blockIdx.x * static_cast<unsigned long long>(blockDim.x);
    float alpha = 1.0 / n;
    unsigned long long samples = static_cast<unsigned long int>(n) * k;
    if(idx < samples){
	    Xoshiro localState;
	    localState.init(seed, idx);
        double randTemp = localState.next_double();
        float logTemp = (log(1.0 - randTemp)) / (log(alpha));
        unsigned int walkLength = ceil(logTemp);
	    double sumKatz = 0.0;
        int currentNode = idx / k;
        double cumDegree = 1.0;
        for(int step = 1; step <= walkLength; step++){
            int currOutDegree = rowIndex[currentNode + 1] - rowIndex[currentNode];
            int nextStep = fabsf(localState.next() % currOutDegree);
            currentNode = colNNZ[rowIndex[currentNode] + nextStep];
            cumDegree *= currOutDegree;
		    sumKatz += cumDegree;
		    cumDegree *= alpha;
        }
        atomicAdd(&katzScore[idx / k], sumKatz);
    }
}
__global__
void WalkSum(double *katzScore, int n, int k, double *sum){
    unsigned long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx < n){
	    katzScore[idx] *= 1.0 / n;
        katzScore[idx] /= k;
        katzScore[idx] += 1.0;
        atomicAdd(sum, katzScore[idx] * katzScore[idx]);
    }
}

__global__
void WalkNormalization(double *katzScore, int n, double *sum){
    unsigned long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx < n){
        katzScore[idx] = katzScore[idx] / sqrt(*sum);
    }
}

int main(int argc, char* argv[]){
    random_device rd;
    unsigned long int seed = rd();;

    // Process CLA
    if(argc != 3){
        fprintf(stderr, "USAGE: %s <file_name> <num_walks>\n\tfile_name: file path, .txt format\n", argv[0]);
        exit(-1);
    }
    string file_name = argv[1];

    //-------------------------------------------------------------------------
    //read graph from command line .txt file
    //Note: graph is assumed to be preprocessed to contiguous node indexes and
    //      has the number of nodes and edges at the top of the file, in
    //      respective order
    //-------------------------------------------------------------------------
    CSR csr(file_name);

    unsigned long int k = atoi(argv[2]);
    unsigned long long samples = static_cast<unsigned long long>(csr.get_node_count()) * k;
    int ThreadsPerBlock = 1024;
    unsigned long long NumWalkBlocks = (samples + ThreadsPerBlock - 1) / ThreadsPerBlock;
    unsigned long long NumNormBlocks = (csr.get_node_count() + ThreadsPerBlock - 1) / ThreadsPerBlock;
    
    //----------- Allocate and Copy to Device Memory --------------------------
    vector<double> katzScore(csr.get_node_count());
    int *d_rowIndex = NULL;
    int *d_colNNZ = NULL;
    double *d_katzScore = NULL;
    double *d_sum = NULL;
    CUDA_CALL(cudaMalloc(&d_rowIndex, csr.get_row_offset().size() * sizeof(int)));
    CUDA_CALL(cudaMalloc(&d_colNNZ, csr.get_column_index().size() * sizeof(int)));
    CUDA_CALL(cudaMalloc(&d_katzScore, csr.get_node_count() * sizeof(double)));
    CUDA_CALL(cudaMalloc(&d_sum, sizeof(double)));
    CUDA_CALL(cudaMemcpy(d_rowIndex, csr.get_row_offset().data(), csr.get_row_offset().size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(d_colNNZ, csr.get_column_index().data(), csr.get_column_index().size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(d_katzScore, 0, csr.get_node_count() * sizeof(double)));
    CUDA_CALL(cudaMemset(d_sum, 0, sizeof(double)));

    //-------------------------------------------------------------------------
    //Call Monte Carlo random walk function
    //Note: integer k used to denote number of walks at each node
    //-------------------------------------------------------------------------
    KatzMonteCarloRandomWalk<<<NumWalkBlocks, ThreadsPerBlock>>>(d_rowIndex, d_colNNZ, d_katzScore, csr.get_node_count(), k, seed);
    WalkSum<<<NumNormBlocks, ThreadsPerBlock>>>(d_katzScore, csr.get_node_count(), k, d_sum);
    WalkNormalization<<<NumNormBlocks, ThreadsPerBlock>>>(d_katzScore, csr.get_node_count(), d_sum);
    CUDA_CALL(cudaMemcpy(katzScore.data(), d_katzScore, csr.get_node_count() * sizeof(double), cudaMemcpyDeviceToHost));

    cudaFree(d_rowIndex);
    cudaFree(d_colNNZ);
    cudaFree(d_katzScore);
    cudaFree(d_sum);
    return 0;
}
