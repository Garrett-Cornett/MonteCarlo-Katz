#include "Xoshiro.h"

#include <stdint.h>

__host__ __device__ 
Xoshiro::Xoshiro(){
    s[0] = 0;
    s[1] = 0;
    s[2] = 0;
    s[3] = 0;
}

__host__ __device__ 
Xoshiro::~Xoshiro(){}

__host__ __device__ 
void Xoshiro::init(const uint64_t seed, int idx){
    uint64_t state = seed + idx;
    for(int i = 0; i < 4; i++){
        uint64_t z = (state += 0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
	    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
        s[i] = z ^ (z >> 31);
    }
}

__host__ __device__ 
uint64_t Xoshiro::next(void){
    const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
    const uint64_t t = s[1] << 17;

    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);

    return result;
}

__host__ __device__ 
double Xoshiro::next_double(void){
    double result = (next() >> 11) * 0x1.0p-53;
    return result;
}


